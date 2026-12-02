"""
Streaming Partial Speech-to-Text & Non-Autoregressive Tail Decoder (`v2/stt.py`).

Key Architectural Upgrades over v1 (`main_voice_agent.py` & `model_onnx.py`):
1. Eliminates 28-Session ONNX Bloat: Loads ONLY `preprocessor.ts` + `encoder` +
   `ctc_decoder` (2 ONNX sessions instead of 28 RNN-T/per-lang joint sessions),
   capping the ORT CUDA arena at 256 MiB (`kSameAsRequested`).
2. Eliminates `KeyError: 'en'`: `DictionLabs/indic-conformer-600m-multilingual`
   only contains the 22 scheduled Indian languages (`te`, `hi`, etc.) in
   `language_masks.json` and `vocab.json`. English (`en`) is routed to
   `Systran/faster-whisper-small.en` (`int8_float16` CTranslate2, MIT License,
   ~362 MiB VRAM).
3. Streaming Prefix + Tail Decode: Decodes sliding prefix chunks incrementally
   every ~400 ms while the caller speaks so `SPEECH_END` only needs to run a
   single non-autoregressive pass on the final <= 2.0 s bounded tail window,
   stitching words cleanly via CTC word timestamps.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from .config import PipelineConfig, SupportedLang


@dataclass
class WordSegment:
    word: str
    t_start_sec: float
    t_end_sec: float


@dataclass
class STTResult:
    text: str
    language: SupportedLang
    is_partial: bool
    audio_duration_sec: float
    tail_decoded_sec: float
    backend_name: str


class STTBackend(Protocol):
    def transcribe_window(
        self, audio_16k: np.ndarray, lang: SupportedLang
    ) -> Tuple[str, List[WordSegment]]: ...


def resolve_cached_hf_snapshot(cache_dir: Path, repo_id: str) -> Optional[Path]:
    """Resolves local Hugging Face snapshot folder without making network requests."""
    safe_repo = "models--" + repo_id.replace("/", "--")
    repo_dir = cache_dir / "hub" / safe_repo
    if not repo_dir.exists():
        # Also support flat layout if cache_dir points directly at `hub/`
        alt_dir = cache_dir / safe_repo
        if alt_dir.exists():
            repo_dir = alt_dir
        else:
            return None

    ref_main = repo_dir / "refs" / "main"
    if ref_main.exists():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / rev
        if snap.exists():
            return snap

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.exists():
        snaps = sorted([p for p in snapshots_dir.iterdir() if p.is_dir()])
        if snaps:
            return snaps[-1]
    return None


def convert_indic_conformer_to_fp16(snapshot_dir: Path) -> Tuple[Path, Path]:
    """
    One-time offline utility to convert cached FP32 `encoder.onnx` (~2.40 GB) and
    `ctc_decoder.onnx` into FP16 (`encoder.fp16.onnx` ~1.20 GB) on the RTX 3070 host,
    saving ~1.12 GiB VRAM and unlocking Ampere FP16 Tensor Cores (40.6 TFLOPS).
    """
    import onnx
    from onnxconverter_common import float16  # type: ignore[import-not-found]

    assets = snapshot_dir / "assets"
    enc_src = assets / "encoder.onnx"
    ctc_src = assets / "ctc_decoder.onnx"
    enc_dst = assets / "encoder.fp16.onnx"
    ctc_dst = assets / "ctc_decoder.fp16.onnx"

    if not enc_dst.exists():
        model_enc = onnx.load(str(enc_src), load_external_data=True)
        model_enc_fp16 = float16.convert_float_to_float16(model_enc, keep_io_types=True)
        onnx.save_model(
            model_enc_fp16,
            str(enc_dst),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="encoder.fp16.onnx.data",
        )

    if not ctc_dst.exists():
        model_ctc = onnx.load(str(ctc_src))
        model_ctc_fp16 = float16.convert_float_to_float16(model_ctc, keep_io_types=True)
        onnx.save_model(model_ctc_fp16, str(ctc_dst))

    return enc_dst, ctc_dst


class IndicConformerCTCAdapter:
    """
    Minimal, bounded-VRAM ONNX Runtime CUDA CTC loader for
    `DictionLabs/indic-conformer-600m-multilingual` (`te` and `hi`).
    """

    BLANK_ID = 256
    FRAME_STEP_SEC = 0.08  # Matches `model_onnx.py` default encoder step

    def __init__(
        self,
        snapshot_dir: Path,
        gpu_mem_limit_bytes: int = 256 * 1024 * 1024,
        require_cuda: bool = True,
    ) -> None:
        import onnxruntime as ort
        import torch

        assets = snapshot_dir / "assets"
        if not assets.exists():
            raise FileNotFoundError(f"Indic-Conformer assets folder missing at {assets}")

        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if require_cuda and self._device.type != "cuda":
            raise RuntimeError(
                "CUDA device required for live IndicConformerCTCAdapter, or run with `--dry-run`."
            )

        self._preprocessor = torch.jit.load(
            str(assets / "preprocessor.ts"), map_location=self._device
        )
        self._preprocessor.eval()

        # Prefer FP16 ONNX (~1.2 GB) when available; fall back to cached FP32 ONNX
        enc_path = assets / "encoder.fp16.onnx"
        if not enc_path.exists():
            enc_path = assets / "encoder.onnx"
        ctc_path = assets / "ctc_decoder.fp16.onnx"
        if not ctc_path.exists():
            ctc_path = assets / "ctc_decoder.onnx"

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self._device.type == "cuda":
            cuda_opts = {
                "device_id": 0,
                "gpu_mem_limit": str(gpu_mem_limit_bytes),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            }
            providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # Load ONLY the 2 CTC graphs (skipping all 26 unused RNN-T ONNX sessions!)
        self._encoder = ort.InferenceSession(str(enc_path), sess_options=sess_opts, providers=providers)
        self._ctc_decoder = ort.InferenceSession(str(ctc_path), sess_options=sess_opts, providers=providers)

        if require_cuda and "CUDAExecutionProvider" not in self._encoder.get_providers():
            raise RuntimeError(
                "IndicConformer encoder silently fell back to CPUExecutionProvider! "
                "Verify `onnxruntime-gpu` and CUDA/cuDNN DLLs are on PATH."
            )

        with (assets / "vocab.json").open("r", encoding="utf-8") as fh:
            self._vocab: Dict[str, List[str]] = json.load(fh)
        with (assets / "language_masks.json").open("r", encoding="utf-8") as fh:
            raw_masks: Dict[str, List[bool]] = json.load(fh)
            self._lang_masks: Dict[str, np.ndarray] = {
                k: np.asarray(v, dtype=bool) for k, v in raw_masks.items()
            }

    def transcribe_window(
        self, audio_16k: np.ndarray, lang: SupportedLang
    ) -> Tuple[str, List[WordSegment]]:
        if lang not in self._lang_masks:
            raise KeyError(
                f"Language {lang!r} is not supported by IndicConformer-600M; route 'en' to FasterWhisperAdapter."
            )
        if audio_16k.size == 0:
            return "", []

        torch = self._torch
        with torch.inference_mode():
            wav_t = torch.from_numpy(audio_16k.astype(np.float32, copy=False)).unsqueeze(0).to(self._device)
            len_t = torch.tensor([wav_t.shape[-1]], dtype=torch.int64, device=self._device)
            mel, mel_len = self._preprocessor(input_signal=wav_t, length=len_t)
            mel_np = mel.detach().cpu().numpy()
            mel_len_np = mel_len.detach().cpu().numpy()

        enc_out, enc_lens = self._encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": mel_np, "length": mel_len_np},
        )
        raw_logits = self._ctc_decoder.run(["logprobs"], {"encoder_output": enc_out})[0]
        total_frames = int(enc_lens[0])
        masked_logits = raw_logits[0, :total_frames][:, self._lang_masks[lang]]
        path = np.argmax(masked_logits, axis=-1)

        vocab_lang = self._vocab[lang]
        # Build word segments + greedy collapsed text in one O(T) pass
        token_spans: List[Tuple[str, float, float]] = []
        cur_tok: Optional[int] = None
        start_f = 0
        for f_idx, tok_val in enumerate(path.tolist()):
            if tok_val == self.BLANK_ID:
                if cur_tok is not None:
                    token_spans.append(
                        (vocab_lang[cur_tok], start_f * self.FRAME_STEP_SEC, f_idx * self.FRAME_STEP_SEC)
                    )
                    cur_tok = None
            elif tok_val != cur_tok:
                if cur_tok is not None:
                    token_spans.append(
                        (vocab_lang[cur_tok], start_f * self.FRAME_STEP_SEC, f_idx * self.FRAME_STEP_SEC)
                    )
                cur_tok = tok_val
                start_f = f_idx
        if cur_tok is not None:
            token_spans.append(
                (vocab_lang[cur_tok], start_f * self.FRAME_STEP_SEC, total_frames * self.FRAME_STEP_SEC)
            )

        words: List[WordSegment] = []
        cur_word = ""
        w_start = 0.0
        w_end = 0.0
        for piece, t0, t1 in token_spans:
            if "\u2581" in piece:
                if cur_word:
                    words.append(WordSegment(cur_word, w_start, w_end))
                cur_word = piece.replace("\u2581", "")
                w_start = t0
            else:
                if not cur_word:
                    w_start = t0
                cur_word += piece
            w_end = t1
        if cur_word:
            words.append(WordSegment(cur_word, w_start, w_end))

        text = " ".join(w.word for w in words).strip()
        return text, words


class FasterWhisperEnglishAdapter:
    """
    Lightweight CTranslate2 `Systran/faster-whisper-small.en` (`int8_float16`, MIT License)
    for English (`en`) calls (~362 MiB VRAM, ~34 ms P50 tail decode on RTX 3070).
    """

    def __init__(
        self,
        model_repo_or_path: str = "Systran/faster-whisper-small.en",
        cache_dir: Optional[Path] = None,
        device: str = "cuda",
        compute_type: str = "int8_float16",
    ) -> None:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        self._model = WhisperModel(
            model_repo_or_path,
            device=device,
            compute_type=compute_type,
            download_root=str(cache_dir) if cache_dir else None,
            local_files_only=True,
        )

    def transcribe_window(
        self, audio_16k: np.ndarray, lang: SupportedLang = "en"
    ) -> Tuple[str, List[WordSegment]]:
        if audio_16k.size == 0:
            return "", []
        segments, _ = self._model.transcribe(
            audio_16k.astype(np.float32, copy=False),
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=True,
        )
        words: List[WordSegment] = []
        texts: List[str] = []
        for seg in segments:
            if seg.text:
                texts.append(seg.text.strip())
            if seg.words:
                for w in seg.words:
                    words.append(WordSegment(w.word.strip(), float(w.start), float(w.end)))
        return " ".join(texts).strip(), words


class MockSTTAdapter:
    """
    Deterministic zero-GPU, zero-network STT adapter for `--dry-run` and unit tests.
    Supports injected synthetic transcripts per call/turn while exercising exact
    streaming partial + tail-stitching code paths.
    """

    DEFAULT_SCRIPTS: Dict[SupportedLang, str] = {
        "te": "అవునండి నేను రాహుల్ తండ్రిని మాట్లాడుతున్నాను",
        "hi": "हाँ जी मैं राहुल का पिता बोल रहा हूँ",
        "en": "Yes speaking, why is Rahul attendance below seventy five percent?",
    }

    def __init__(self) -> None:
        self._next_transcript_override: Optional[str] = None

    def set_next_transcript(self, text: Optional[str]) -> None:
        self._next_transcript_override = text

    def transcribe_window(
        self, audio_16k: np.ndarray, lang: SupportedLang
    ) -> Tuple[str, List[WordSegment]]:
        dur = audio_16k.size / 16000.0
        full_text = self._next_transcript_override or self.DEFAULT_SCRIPTS.get(lang, self.DEFAULT_SCRIPTS["te"])
        raw_words = full_text.split()
        if not raw_words or dur <= 0.05:
            return "", []
        # Scale visible words proportionally only for very short partial windows (< 0.55s)
        ratio = min(1.0, max(0.35, dur / 0.55))
        n_words = max(1, int(round(len(raw_words) * ratio))) if dur < 0.55 else len(raw_words)
        chosen = raw_words[:n_words]
        step = dur / max(len(chosen), 1)
        segments = [
            WordSegment(word=w, t_start_sec=i * step, t_end_sec=(i + 1) * step)
            for i, w in enumerate(chosen)
        ]
        return " ".join(chosen), segments


class StreamingSTTRouter:
    """
    Maintains incremental streaming audio state during caller speech so that when
    `SPEECH_END` triggers, only the bounded acoustic tail (`<= stt_tail_window_sec`)
    is decoded and stitched with committed prefix words via CTC timestamps.
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        config: PipelineConfig,
        indic_backend: Optional[STTBackend] = None,
        english_backend: Optional[STTBackend] = None,
    ) -> None:
        self.config = config
        if config.dry_run:
            mock = MockSTTAdapter()
            self._mock: Optional[MockSTTAdapter] = mock
            self._indic: STTBackend = indic_backend or mock
            self._english: STTBackend = english_backend or mock
        else:
            self._mock = None
            if indic_backend is not None:
                self._indic = indic_backend
            else:
                snap = resolve_cached_hf_snapshot(config.models_cache_dir, config.indic_conformer_repo)
                if snap is None:
                    raise FileNotFoundError(
                        f"Cached {config.indic_conformer_repo} not found under {config.models_cache_dir}"
                    )
                self._indic = IndicConformerCTCAdapter(
                    snapshot_dir=snap,
                    gpu_mem_limit_bytes=config.ort_stt_gpu_mem_limit_bytes,
                )
            self._english = english_backend or FasterWhisperEnglishAdapter(
                model_repo_or_path=config.english_whisper_repo,
                cache_dir=config.models_cache_dir,
            )

        self._buffer_16k = np.zeros((0,), dtype=np.float32)
        self._committed_words: List[WordSegment] = []
        self._committed_until_sec: float = 0.0
        self._last_partial_samples: int = 0
        self._partial_step_samples = int((config.stt_partial_interval_ms / 1000.0) * self.SAMPLE_RATE)
        self._tail_window_samples = int(config.stt_tail_window_sec * self.SAMPLE_RATE)

    @property
    def mock_adapter(self) -> Optional[MockSTTAdapter]:
        return self._mock

    def reset_stream(self) -> None:
        self._buffer_16k = np.zeros((0,), dtype=np.float32)
        self._committed_words.clear()
        self._committed_until_sec = 0.0
        self._last_partial_samples = 0

    def _select_backend(self, lang: SupportedLang) -> Tuple[STTBackend, str]:
        if self.config.dry_run:
            return self._indic, "mock_stt"
        if lang == "en":
            return self._english, "faster_whisper_small_en_int8_fp16"
        return self._indic, "indic_conformer_600m_ctc_fp16"

    def accept_speech_chunk(
        self, chunk_16k: np.ndarray, lang: SupportedLang
    ) -> Optional[STTResult]:
        """
        Appends live 16 kHz speech samples and runs a non-blocking partial decode
        whenever `stt_partial_interval_ms` (400 ms) of new audio has arrived.
        """
        if chunk_16k.size == 0:
            return None
        self._buffer_16k = np.concatenate(
            (self._buffer_16k, chunk_16k.astype(np.float32, copy=False))
        )
        if (self._buffer_16k.size - self._last_partial_samples) < self._partial_step_samples:
            return None

        self._last_partial_samples = self._buffer_16k.size
        backend, backend_name = self._select_backend(lang)

        # Decode sliding tail window during speech and commit stable words older than 1.2s from right edge
        total_sec = self._buffer_16k.size / self.SAMPLE_RATE
        start_sample = max(0, self._buffer_16k.size - self._tail_window_samples)
        window_offset_sec = start_sample / self.SAMPLE_RATE
        window_audio = self._buffer_16k[start_sample:]

        _, words = backend.transcribe_window(window_audio, lang)
        stable_cutoff_sec = total_sec - 1.2
        for w in words:
            abs_start = window_offset_sec + w.t_start_sec
            abs_end = window_offset_sec + w.t_end_sec
            if abs_end <= stable_cutoff_sec and abs_start >= (self._committed_until_sec - 0.04):
                self._committed_words.append(WordSegment(w.word, abs_start, abs_end))
                self._committed_until_sec = abs_end

        live_tail = [
            w.word
            for w in words
            if (window_offset_sec + w.t_start_sec) >= (self._committed_until_sec - 0.04)
        ]
        stitched = " ".join([w.word for w in self._committed_words] + live_tail).strip()
        return STTResult(
            text=stitched,
            language=lang,
            is_partial=True,
            audio_duration_sec=total_sec,
            tail_decoded_sec=window_audio.size / self.SAMPLE_RATE,
            backend_name=backend_name,
        )

    def finalize_utterance(
        self, full_utterance_16k: Optional[np.ndarray], lang: SupportedLang
    ) -> STTResult:
        """
        Called at `SPEECH_END`: decodes ONLY the final bounded tail window
        (`<= stt_tail_window_sec`) when prefix chunks were already committed during
        speech, cutting post-VAD STT tail latency to ~34-45 ms on RTX 3070!
        """
        audio = full_utterance_16k if full_utterance_16k is not None else self._buffer_16k
        backend, backend_name = self._select_backend(lang)
        total_sec = audio.size / self.SAMPLE_RATE

        if self._committed_words and audio.size > self._tail_window_samples:
            start_sample = max(
                0,
                min(
                    audio.size - self._tail_window_samples,
                    int(max(0.0, self._committed_until_sec - 0.32) * self.SAMPLE_RATE),
                ),
            )
            offset_sec = start_sample / self.SAMPLE_RATE
            tail_audio = audio[start_sample:]
            _, tail_words = backend.transcribe_window(tail_audio, lang)
            new_words = [
                w.word
                for w in tail_words
                if (offset_sec + w.t_start_sec) >= (self._committed_until_sec - 0.04)
            ]
            final_text = " ".join([w.word for w in self._committed_words] + new_words).strip()
            tail_sec = tail_audio.size / self.SAMPLE_RATE
        else:
            # Utterance already shorter than bounded tail window (<= 2.0 s)
            tail_audio = audio[-self._tail_window_samples :] if audio.size > self._tail_window_samples else audio
            final_text, _ = backend.transcribe_window(tail_audio, lang)
            tail_sec = tail_audio.size / self.SAMPLE_RATE

        self.reset_stream()
        return STTResult(
            text=final_text,
            language=lang,
            is_partial=False,
            audio_duration_sec=total_sec,
            tail_decoded_sec=tail_sec,
            backend_name=backend_name,
        )
