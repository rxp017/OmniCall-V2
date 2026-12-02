"""
Streaming Silero VAD v5 End-Pointing on CPU (`v2/vad.py`).

- Runs strictly on CPU (0 MB VRAM, ~0.8-1.5 ms per 32 ms / 512-sample frame).
- Configurable `min_silence_duration_ms` in [160, 300], defaulting to 200 ms.
- Emits `SPEECH_START` (triggers immediate barge-in `turn_epoch` bump + RTP flush),
  `SPEECH_CHUNK` (streams audio to partial STT), and `SPEECH_END` (stamps both
  `t_last_voiced_ns` and `t_vad_end_ns` so VAD hangover is honestly counted).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Protocol

import numpy as np

from .telemetry import now_ns

VADEventType = Literal["SPEECH_START", "SPEECH_CHUNK", "SPEECH_END"]


@dataclass
class VADEvent:
    """Discrete streaming event emitted by `SileroVADEndpoint`."""

    kind: VADEventType
    t_event_ns: int
    speech_prob: float
    frame_16k: np.ndarray
    utterance_16k: Optional[np.ndarray] = None
    t_last_voiced_ns: Optional[int] = None
    hangover_ms: float = 0.0


class VADProbabilityBackend(Protocol):
    """Interface for scoring 512-sample (32 ms @ 16 kHz) frames."""

    def reset_states(self) -> None: ...

    def score_frame(self, frame_512: np.ndarray) -> float: ...


class SileroOnnxVADBackend:
    """
    CPU ONNX Runtime backend for Silero VAD (`snakers4/silero-vad`, MIT License).
    Supports both Silero v5 (`state` [2, 1, 128] + 64-sample context) and v4 (`h`, `c`).
    """

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = {inp.name for inp in self._session.get_inputs()}
        self._is_v5 = "state" in input_names
        self.reset_states()

    def reset_states(self) -> None:
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, 64), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def score_frame(self, frame_512: np.ndarray) -> float:
        x = frame_512.astype(np.float32, copy=False).reshape(1, 512)
        sr = np.array(16000, dtype=np.int64)
        if self._is_v5:
            x_ctx = np.concatenate((self._context, x), axis=1)
            out, self._state = self._session.run(
                None,
                {"input": x_ctx, "state": self._state, "sr": sr},
            )
            self._context = x_ctx[:, -64:]
            return float(np.squeeze(out))
        out, self._h, self._c = self._session.run(
            None,
            {"input": x, "sr": sr, "h": self._h, "c": self._c},
        )
        return float(np.squeeze(out))


class MockEnergyVADBackend:
    """
    Deterministic, zero-download CPU VAD backend for `--dry-run` and unit tests.
    Maps voiced RMS + zero-crossing envelope of a 512-sample frame to [0.0, 1.0].
    """

    def __init__(self, rms_floor: float = 0.015) -> None:
        self._rms_floor = rms_floor

    def reset_states(self) -> None:
        pass

    def score_frame(self, frame_512: np.ndarray) -> float:
        if frame_512.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(frame_512.astype(np.float32)))))
        if rms <= self._rms_floor:
            return round(min(0.15, (rms / max(self._rms_floor, 1e-6)) * 0.15), 4)
        # Smooth saturating speech probability in [0.55, 0.99]
        ratio = min((rms - self._rms_floor) / 0.08, 1.0)
        return round(0.55 + 0.44 * ratio, 4)


def build_vad_backend(models_cache_dir: Path, dry_run: bool = False) -> VADProbabilityBackend:
    """Loads cached Silero ONNX on CPU if present; uses MockEnergyVADBackend in --dry-run."""
    if dry_run:
        return MockEnergyVADBackend()

    candidates = [
        models_cache_dir / "silero_vad.onnx",
        models_cache_dir / "silero" / "silero_vad.onnx",
    ]
    for path in candidates:
        if path.exists():
            return SileroOnnxVADBackend(path)

    # Try installed `silero_vad` package data file if installed in `.venv` (local disk only, no network)
    try:
        import importlib.resources as pkg_resources
        import silero_vad  # type: ignore[import-not-found]

        data_path = Path(str(pkg_resources.files(silero_vad) / "data" / "silero_vad.onnx"))
        if data_path.exists():
            return SileroOnnxVADBackend(data_path)
    except Exception:
        pass

    raise FileNotFoundError(
        "Cached silero_vad.onnx not found in models_cache or local `silero-vad` package. "
        "Install `silero-vad` on the target RTX 3070 host or run with `--dry-run`."
    )


class SileroVADEndpoint:
    """
    Streaming 32 ms frame state machine with pre-roll buffer, instant SPEECH_START
    for barge-in, and exact hangover frame counting for SPEECH_END.
    """

    FRAME_MS = 32.0
    FRAME_SAMPLES = 512

    def __init__(
        self,
        backend: VADProbabilityBackend,
        min_silence_duration_ms: int = 200,
        speech_threshold: float = 0.50,
        min_speech_duration_ms: int = 96,
        pre_roll_frames: int = 2,
    ) -> None:
        if not (160 <= min_silence_duration_ms <= 300):
            raise ValueError(
                f"min_silence_duration_ms must be in [160, 300], got {min_silence_duration_ms}"
            )
        self.backend = backend
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_threshold = speech_threshold
        self.neg_threshold = max(0.15, speech_threshold - 0.15)
        self.min_speech_frames = max(1, int(math.ceil(min_speech_duration_ms / self.FRAME_MS)))
        self.silence_hangover_frames = max(1, int(math.ceil(min_silence_duration_ms / self.FRAME_MS)))
        self.pre_roll_frames = pre_roll_frames

        self._pre_roll: List[np.ndarray] = []
        self._utterance_frames: List[np.ndarray] = []
        self._triggered: bool = False
        self._voiced_run: int = 0
        self._silence_run: int = 0
        self._t_last_voiced_ns: Optional[int] = None

    def reset(self) -> None:
        self.backend.reset_states()
        self._pre_roll.clear()
        self._utterance_frames.clear()
        self._triggered = False
        self._voiced_run = 0
        self._silence_run = 0
        self._t_last_voiced_ns = None

    @property
    def is_speaking(self) -> bool:
        return self._triggered

    def process_frame(self, frame_512: np.ndarray, t_frame_ns: Optional[int] = None) -> List[VADEvent]:
        """Processes a single 512-sample (32 ms @ 16 kHz) frame and returns 0..2 VADEvents."""
        if frame_512.size != self.FRAME_SAMPLES:
            raise ValueError(f"Expected {self.FRAME_SAMPLES} samples (32 ms @ 16kHz), got {frame_512.size}")

        ts = t_frame_ns if t_frame_ns is not None else now_ns()
        prob = self.backend.score_frame(frame_512)
        events: List[VADEvent] = []

        if not self._triggered:
            self._pre_roll.append(frame_512.copy())
            if len(self._pre_roll) > self.pre_roll_frames:
                self._pre_roll.pop(0)

            if prob >= self.speech_threshold:
                self._voiced_run += 1
                self._t_last_voiced_ns = ts
                if self._voiced_run >= self.min_speech_frames:
                    self._triggered = True
                    self._silence_run = 0
                    self._utterance_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    events.append(
                        VADEvent(
                            kind="SPEECH_START",
                            t_event_ns=ts,
                            speech_prob=prob,
                            frame_16k=frame_512,
                        )
                    )
                    events.append(
                        VADEvent(
                            kind="SPEECH_CHUNK",
                            t_event_ns=ts,
                            speech_prob=prob,
                            frame_16k=np.concatenate(self._utterance_frames),
                        )
                    )
            else:
                self._voiced_run = 0
            return events

        # Currently inside active speech segment
        self._utterance_frames.append(frame_512.copy())
        events.append(
            VADEvent(
                kind="SPEECH_CHUNK",
                t_event_ns=ts,
                speech_prob=prob,
                frame_16k=frame_512,
            )
        )

        if prob >= self.neg_threshold:
            self._silence_run = 0
            self._t_last_voiced_ns = ts
        else:
            self._silence_run += 1
            if self._silence_run >= self.silence_hangover_frames:
                t_end = now_ns()
                utterance = np.concatenate(self._utterance_frames)
                last_voiced = self._t_last_voiced_ns or ts
                hangover_ms = self._silence_run * self.FRAME_MS
                # Reset state for next turn while keeping RNN state warm
                self._utterance_frames.clear()
                self._triggered = False
                self._voiced_run = 0
                self._silence_run = 0
                self._t_last_voiced_ns = None
                events.append(
                    VADEvent(
                        kind="SPEECH_END",
                        t_event_ns=t_end,
                        speech_prob=prob,
                        frame_16k=frame_512,
                        utterance_16k=utterance,
                        t_last_voiced_ns=last_voiced,
                        hangover_ms=hangover_ms,
                    )
                )

        return events
