"""
Low-Latency Multilingual TTS Router (`v2/tts.py`).

Replaces v1 `ai4bharat/indic-parler-tts` (7.3-10.8 s first-chunk latency) with
non-autoregressive sub-180 ms neural engines:

- English (`en`): `hexgrad/Kokoro-82M` (`onnx-community/Kokoro-82M-v1.0-ONNX`,
  Apache-2.0 License, 24 kHz, ~285 MiB GPU VRAM).
  * `ENGLISH_VOICE_ACCENT=neutral` (default) -> `af_heart` (or `am_michael`)
  * `ENGLISH_VOICE_ACCENT=indian` -> `hf_alpha` (or `hm_omega`)
- Telugu (`te`): `rhasspy/piper-voices` `te_IN-padmavathi-medium.onnx`
  (CC-BY-4.0 IndicVoices-R, 22.05 kHz, 0 MiB GPU VRAM on CPU default).
- Hindi (`hi`):
  * `HI_TTS_BACKEND=piper` (default): `hi_IN-priyamvada-medium.onnx` (CPU, 0 MiB
    VRAM; per-voice `MODEL_CARD` dataset terms flagged in docs).
  * `HI_TTS_BACKEND=kokoro`: `hexgrad/Kokoro-82M` `hf_alpha` (Apache-2.0, shares
    exact `en` ONNX session for 0 MiB extra VRAM).
- Meta MMS-TTS (`facebook/mms-tts-tel`/`hin`) is intentionally excluded due to
  its non-commercial `CC-BY-NC 4.0` license.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Protocol, Tuple

import numpy as np

from .config import PipelineConfig, SupportedLang


@dataclass(frozen=True)
class SynthesizedChunk:
    audio_f32: np.ndarray
    sample_rate: int
    voice_id: str
    backend_name: str


class TTSEngine(Protocol):
    def synthesize(self, text: str, voice_id: str, lang: SupportedLang) -> SynthesizedChunk: ...


class KokoroONNXEngine:
    """
    Wrapper for `kokoro-onnx` / `hexgrad/Kokoro-82M` (Apache-2.0, 24,000 Hz).
    Switches voice style embeddings (`af_heart`, `am_michael`, `hf_alpha`) at
    zero extra VRAM cost.
    """

    SAMPLE_RATE = 24000

    def __init__(self, cache_dir: Path) -> None:
        from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

        kokoro_dir = cache_dir / "kokoro"
        model_path = kokoro_dir / "kokoro-v1.0.fp16.onnx"
        if not model_path.exists():
            model_path = kokoro_dir / "kokoro-v1.0.onnx"
        voices_path = kokoro_dir / "voices-v1.0.bin"
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro ONNX assets not found in {kokoro_dir}. "
                "Place `kokoro-v1.0.fp16.onnx` and `voices-v1.0.bin` in `models_cache/kokoro/` "
                "on the RTX 3070 host, or run `--dry-run`."
            )
        self._kokoro = Kokoro(str(model_path), str(voices_path))

    def synthesize(self, text: str, voice_id: str, lang: SupportedLang) -> SynthesizedChunk:
        kokoro_lang = "hi" if lang == "hi" else "en-us"
        samples, sr = self._kokoro.create(
            text.strip(),
            voice=voice_id,
            speed=1.05,
            lang=kokoro_lang,
        )
        return SynthesizedChunk(
            audio_f32=np.asarray(samples, dtype=np.float32),
            sample_rate=int(sr),
            voice_id=voice_id,
            backend_name="kokoro_82m_onnx",
        )


class PiperONNXEngine:
    """
    Wrapper for `piper-tts` ONNX VITS voices (`te_IN-padmavathi-medium`,
    `hi_IN-priyamvada-medium`) running on CPU (`0 MiB` VRAM) by default.
    """

    def __init__(self, cache_dir: Path, use_cuda: bool = False) -> None:
        self.cache_dir = cache_dir / "piper"
        self.use_cuda = use_cuda
        self._voices: Dict[str, object] = {}

    def _get_voice(self, voice_id: str) -> object:
        if voice_id in self._voices:
            return self._voices[voice_id]
        from piper.voice import PiperVoice  # type: ignore[import-not-found]

        onnx_path = self.cache_dir / f"{voice_id}.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"Piper voice {onnx_path} not found. Place `{voice_id}.onnx` and "
                f"`{voice_id}.onnx.json` in `{self.cache_dir}` or run `--dry-run`."
            )
        voice = PiperVoice.load(str(onnx_path), use_cuda=self.use_cuda)
        self._voices[voice_id] = voice
        return voice

    def synthesize(self, text: str, voice_id: str, lang: SupportedLang) -> SynthesizedChunk:
        voice = self._get_voice(voice_id)
        pcm_chunks = []
        sr = 22050
        # Compatible with both piper-tts 1.2 (`synthesize_stream_raw`) and 1.3 (`synthesize`)
        if hasattr(voice, "synthesize_stream_raw"):
            sr = int(getattr(voice.config, "sample_rate", 22050))  # type: ignore[attr-defined]
            for raw_bytes in voice.synthesize_stream_raw(text.strip()):  # type: ignore[attr-defined]
                pcm_chunks.append(np.frombuffer(raw_bytes, dtype=np.int16))
        else:
            for chunk in voice.synthesize(text.strip()):  # type: ignore[attr-defined]
                sr = int(getattr(chunk, "sample_rate", 22050))
                raw_bytes = getattr(chunk, "audio_int16_bytes", b"")
                if raw_bytes:
                    pcm_chunks.append(np.frombuffer(raw_bytes, dtype=np.int16))

        if not pcm_chunks:
            return SynthesizedChunk(
                audio_f32=np.zeros((0,), dtype=np.float32),
                sample_rate=sr,
                voice_id=voice_id,
                backend_name="piper_vits_onnx",
            )
        pcm = np.concatenate(pcm_chunks).astype(np.float32) / 32768.0
        return SynthesizedChunk(
            audio_f32=pcm,
            sample_rate=sr,
            voice_id=voice_id,
            backend_name="piper_vits_onnx",
        )


class MockTTSEngine:
    """
    Deterministic zero-GPU, zero-download TTS synthesizer for `--dry-run` and tests.
    Generates clean speech-band (180-320 Hz harmonic) waveform bursts sized
    proportionally to word count so resamplers and RTP framers exercise real DSP.
    """

    def synthesize(self, text: str, voice_id: str, lang: SupportedLang) -> SynthesizedChunk:
        clean = text.strip()
        if not clean:
            return SynthesizedChunk(np.zeros((0,), dtype=np.float32), 24000, voice_id, "mock_tts")
        sr = 24000 if lang == "en" else 22050
        words = max(1, len(clean.split()))
        dur_sec = min(2.4, max(0.24, words * 0.22))
        n_samples = int(sr * dur_sec)
        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        f0 = 210.0 if voice_id.startswith(("af_", "hf_", "te_IN", "hi_IN")) else 135.0
        envelope = np.minimum(1.0, np.arange(n_samples, dtype=np.float32) / (0.01 * sr))
        wave = 0.25 * (np.sin(2.0 * np.pi * f0 * t) + 0.4 * np.sin(4.0 * np.pi * f0 * t)) * envelope
        return SynthesizedChunk(
            audio_f32=wave.astype(np.float32),
            sample_rate=sr,
            voice_id=voice_id,
            backend_name="mock_tts",
        )


BACKCHANNEL_TEXTS: Dict[SupportedLang, str] = {
    "te": "సరే",
    "hi": "जी",
    "en": "Okay",
}


class FastTTSRouter:
    """
    Routes clauses to Kokoro-82M (`en` neutral/indian + optional `hi`) or Piper VITS
    (`te` + `hi`), with pre-synthesized optional backchannel clips.
    """

    def __init__(
        self,
        config: PipelineConfig,
        kokoro_engine: Optional[TTSEngine] = None,
        piper_engine: Optional[TTSEngine] = None,
    ) -> None:
        self.config = config
        if config.dry_run:
            mock = MockTTSEngine()
            self._kokoro: TTSEngine = kokoro_engine or mock
            self._piper: TTSEngine = piper_engine or mock
        else:
            self._kokoro = kokoro_engine or KokoroONNXEngine(config.models_cache_dir)
            self._piper = piper_engine or PiperONNXEngine(
                config.models_cache_dir, use_cuda=config.piper_use_cuda
            )

        self._backchannel_cache: Dict[SupportedLang, SynthesizedChunk] = {}
        if config.enable_backchannel:
            for lg in ("te", "hi", "en"):
                self._backchannel_cache[lg] = self.synthesize_clause_sync(
                    BACKCHANNEL_TEXTS[lg], lg  # type: ignore[arg-type]
                )

    def resolve_route(self, lang: SupportedLang) -> Tuple[TTSEngine, str]:
        if lang == "en":
            return self._kokoro, self.config.resolve_english_voice_id()
        if lang == "hi":
            if self.config.hi_tts_backend == "kokoro":
                return self._kokoro, self.config.kokoro_indian_voice
            return self._piper, self.config.piper_hi_voice
        return self._piper, self.config.piper_te_voice

    def synthesize_clause_sync(self, text: str, lang: SupportedLang) -> SynthesizedChunk:
        engine, voice_id = self.resolve_route(lang)
        return engine.synthesize(text, voice_id=voice_id, lang=lang)

    async def synthesize_clause_async(
        self,
        text: str,
        lang: SupportedLang,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[SynthesizedChunk]:
        if cancel_event is not None and cancel_event.is_set():
            return None
        chunk = await asyncio.to_thread(self.synthesize_clause_sync, text, lang)
        if cancel_event is not None and cancel_event.is_set():
            return None
        return chunk

    def get_backchannel_clip(self, lang: SupportedLang) -> Optional[SynthesizedChunk]:
        if not self.config.enable_backchannel:
            return None
        if lang not in self._backchannel_cache:
            self._backchannel_cache[lang] = self.synthesize_clause_sync(
                BACKCHANNEL_TEXTS[lang], lang
            )
        return self._backchannel_cache[lang]
