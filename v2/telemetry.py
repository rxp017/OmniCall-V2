"""
Stage-by-stage nanosecond timing instrumentation for OmniCall v2.

Stamps `time.perf_counter_ns()` across every voice turn boundary and writes
structured JSONL records to `logs/latency_runs.jsonl` without logging secrets.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Literal, Optional

MetricMode = Literal["DRY_RUN_MOCK", "MEASURED"]


def now_ns() -> int:
    """Monotonic nanosecond clock for stage-boundary latency stamps."""
    return time.perf_counter_ns()


def _delta_ms(start_ns: Optional[int], end_ns: Optional[int]) -> Optional[float]:
    if start_ns is None or end_ns is None or end_ns < start_ns:
        return None
    return round((end_ns - start_ns) / 1_000_000.0, 3)


@dataclass
class TurnTelemetry:
    """
    Captures exact `time.perf_counter_ns()` timestamps across a single caller turn.

    Note on VAD hangover accounting:
    - `t_last_voiced`: timestamp of the caller's final voiced 32 ms frame.
    - `t_vad_end`: timestamp when Silero VAD hangover (`min_silence_duration_ms`) expires.
    Both `e2e_from_last_voiced_ms` (true caller-perceived turnaround including VAD
    hangover) and `e2e_from_vad_end_ms` (post-endpointing compute turnaround) are logged.
    """

    call_id: str
    turn_epoch: int
    language: str
    metric_mode: MetricMode = "MEASURED"
    route: str = "unknown"  # "fsm" | "llm_local" | "llm_gemini_fallback" | "cancelled"
    fsm_state_before: str = ""
    fsm_state_after: str = ""
    intent: str = ""
    english_voice_accent: str = "neutral"

    # Required nanosecond stage stamps
    t_last_voiced: Optional[int] = None
    t_vad_end: Optional[int] = None
    t_rtp_resampled: Optional[int] = None
    t_stt_done: Optional[int] = None
    t_fsm_or_llm_ttft: Optional[int] = None
    t_first_clause: Optional[int] = None
    t_tts_first_chunk: Optional[int] = None
    t_playout_sent: Optional[int] = None

    # Metadata (never cheated by backchannel)
    vad_hangover_configured_ms: int = 200
    backchannel_played: bool = False
    barge_in_cancelled: bool = False
    gemini_fallback_used: bool = False
    first_clause_words: int = 0
    first_clause_tokens: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        """Serializes raw ns stamps and derived millisecond stage durations."""
        vad_hangover_actual_ms = _delta_ms(self.t_last_voiced, self.t_vad_end)
        if vad_hangover_actual_ms is None:
            vad_hangover_actual_ms = float(self.vad_hangover_configured_ms)

        anchor_after_vad = self.t_rtp_resampled or self.t_vad_end
        stt_tail_ms = _delta_ms(anchor_after_vad, self.t_stt_done)
        brain_ttft_ms = _delta_ms(self.t_stt_done, self.t_fsm_or_llm_ttft)
        first_clause_decode_ms = _delta_ms(self.t_fsm_or_llm_ttft, self.t_first_clause)
        tts_first_chunk_ms = _delta_ms(self.t_first_clause, self.t_tts_first_chunk)
        playout_ms = _delta_ms(self.t_tts_first_chunk, self.t_playout_sent)
        post_vad_ms = _delta_ms(self.t_vad_end, self.t_playout_sent)

        if self.t_last_voiced is not None and self.t_playout_sent is not None:
            e2e_total_ms = _delta_ms(self.t_last_voiced, self.t_playout_sent)
        elif post_vad_ms is not None:
            e2e_total_ms = round(vad_hangover_actual_ms + post_vad_ms, 3)
        else:
            e2e_total_ms = None

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "metric_mode": self.metric_mode,
            "call_id": self.call_id,
            "turn_epoch": self.turn_epoch,
            "language": self.language,
            "english_voice_accent": self.english_voice_accent,
            "route": self.route,
            "intent": self.intent,
            "fsm_state_before": self.fsm_state_before,
            "fsm_state_after": self.fsm_state_after,
            "barge_in_cancelled": self.barge_in_cancelled,
            "backchannel_played": self.backchannel_played,
            "gemini_fallback_used": self.gemini_fallback_used,
            "first_clause_words": self.first_clause_words,
            "first_clause_tokens": self.first_clause_tokens,
            "stamps_ns": {
                "t_last_voiced": self.t_last_voiced,
                "t_vad_end": self.t_vad_end,
                "t_rtp_resampled": self.t_rtp_resampled,
                "t_stt_done": self.t_stt_done,
                "t_fsm_or_llm_ttft": self.t_fsm_or_llm_ttft,
                "t_first_clause": self.t_first_clause,
                "t_tts_first_chunk": self.t_tts_first_chunk,
                "t_playout_sent": self.t_playout_sent,
            },
            "stages_ms": {
                "vad_hangover_ms": vad_hangover_actual_ms,
                "rtp_resample_after_vad_ms": _delta_ms(self.t_vad_end, self.t_rtp_resampled),
                "stt_tail_ms": stt_tail_ms,
                "fsm_or_llm_ttft_ms": brain_ttft_ms,
                "llm_first_clause_ms": first_clause_decode_ms,
                "tts_first_chunk_ms": tts_first_chunk_ms,
                "playout_dispatch_ms": playout_ms,
                "e2e_from_vad_end_ms": post_vad_ms,
                "e2e_total_including_vad_ms": e2e_total_ms,
            },
            "extra": self.extra,
        }


class TelemetryLogger:
    """Thread-safe JSONL writer for `logs/latency_runs.jsonl`."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def write(self, turn: TurnTelemetry) -> Dict[str, Any]:
        record = turn.to_record()
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record
