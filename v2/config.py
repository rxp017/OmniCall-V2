"""
Configuration and HITAM attendance domain models for OmniCall v2.

Strictly avoids printing, logging, or exposing secret environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

SupportedLang = Literal["te", "hi", "en"]
EnglishAccent = Literal["neutral", "indian"]
TransportKind = Literal["sip", "audiosocket", "dry-run"]
HiTTSBackend = Literal["piper", "kokoro"]

SUPPORTED_LANGUAGES = ("te", "hi", "en")
ATTENDANCE_DEFAULTER_THRESHOLD_PCT = 75.0
EARLY_HANGUP_THRESHOLD_SEC = 12.0


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _discover_models_cache() -> Path:
    """
    Resolves local models_cache path. If ./models_cache does not contain cached
    weights yet, checks sibling ../omnicall/models_cache (strictly read-only).
    """
    configured = os.getenv("OMNICALL_MODELS_CACHE", "").strip()
    if configured:
        p = Path(configured).resolve()
        if p.exists():
            return p

    local_cache = Path("./models_cache").resolve()
    if (local_cache / "hub").exists():
        return local_cache

    try:
        sibling_v1_cache = (Path(__file__).resolve().parent.parent.parent / "omnicall" / "models_cache").resolve()
        if sibling_v1_cache.exists():
            return sibling_v1_cache
    except OSError:
        pass

    return local_cache


def normalize_indian_phone(raw_number: str) -> str:
    """Normalizes Indian mobile numbers to +91XXXXXXXXXX (from voice_broadcast_demo)."""
    cleaned = str(raw_number).strip().replace(" ", "").replace("-", "")
    if cleaned.startswith("+91"):
        cleaned = cleaned[3:]
    elif cleaned.startswith("91") and len(cleaned) == 12:
        cleaned = cleaned[2:]
    elif cleaned.startswith("0") and len(cleaned) == 11:
        cleaned = cleaned[1:]
    return f"+91{cleaned}"


@dataclass(frozen=True)
class AttendanceCallContext:
    """Per-call HITAM student attendance record (<75% notification domain)."""

    parent_name: str = "Parent"
    student_name: str = "Student"
    attendance_pct: float = 68.5
    department: str = "CSE"
    college_name: str = "HITAM"
    parent_phone: str = "+919000000000"
    language_hint: Optional[SupportedLang] = "te"

    def __post_init__(self) -> None:
        if self.language_hint is not None and self.language_hint not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language_hint={self.language_hint!r}; expected one of {SUPPORTED_LANGUAGES} or None."
            )

    @property
    def is_defaulter(self) -> bool:
        return float(self.attendance_pct) < ATTENDANCE_DEFAULTER_THRESHOLD_PCT

    @property
    def normalized_phone(self) -> str:
        return normalize_indian_phone(self.parent_phone)


@dataclass
class PipelineConfig:
    """Validated runtime configuration for OmniCall v2."""

    default_language: SupportedLang = field(
        default_factory=lambda: os.getenv("DEFAULT_LANGUAGE", "te").strip().lower()  # type: ignore[return-value]
    )
    english_voice_accent: EnglishAccent = field(
        default_factory=lambda: os.getenv("ENGLISH_VOICE_ACCENT", "neutral").strip().lower()  # type: ignore[return-value]
    )
    hi_tts_backend: HiTTSBackend = field(
        default_factory=lambda: os.getenv("HI_TTS_BACKEND", "piper").strip().lower()  # type: ignore[return-value]
    )
    piper_use_cuda: bool = field(default_factory=lambda: _env_bool("PIPER_USE_CUDA", False))

    # VAD parameters (Silero VAD v5 on CPU)
    vad_min_silence_ms: int = field(
        default_factory=lambda: int(os.getenv("VAD_MIN_SILENCE_MS", "200"))
    )
    vad_speech_threshold: float = field(
        default_factory=lambda: float(os.getenv("VAD_SPEECH_THRESHOLD", "0.50"))
    )
    vad_min_speech_ms: int = field(
        default_factory=lambda: int(os.getenv("VAD_MIN_SPEECH_MS", "128"))
    )

    # STT parameters
    models_cache_dir: Path = field(default_factory=_discover_models_cache)
    indic_conformer_repo: str = "DictionLabs/indic-conformer-600m-multilingual"
    english_whisper_repo: str = "Systran/faster-whisper-small.en"
    ort_stt_gpu_mem_limit_bytes: int = 256 * 1024 * 1024  # Bounded 256 MiB ORT CUDA arena
    stt_partial_interval_ms: int = 400
    stt_tail_window_sec: float = 2.0

    # Local LLM parameters (llama-server / llama.cpp)
    llama_server_url: str = field(
        default_factory=lambda: os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
    )
    llm_model_alias: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_ALIAS", "gemma-3-4b-it-Q4_K_M")
    )
    llm_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "55"))
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.25"))
    )
    llm_cache_prompt: bool = field(
        default_factory=lambda: _env_bool("LLM_CACHE_PROMPT", True)
    )
    llm_timeout_sec: float = 3.5

    # Clause chunker parameters (tuned for Indic 2x-3x subword inflation)
    clause_max_words_en: int = 6
    clause_max_words_indic: int = 5
    clause_min_words_on_comma: int = 2

    # Strictly disabled-by-default flags
    enable_gemini_fallback: bool = field(
        default_factory=lambda: _env_bool("ENABLE_GEMINI_FALLBACK", False)
    )
    enable_backchannel: bool = field(
        default_factory=lambda: _env_bool("ENABLE_BACKCHANNEL", False)
    )

    # TTS voice identifiers
    kokoro_neutral_voice: str = "af_heart"
    kokoro_neutral_male_voice: str = "am_michael"
    kokoro_indian_voice: str = "hf_alpha"
    piper_te_voice: str = "te_IN-padmavathi-medium"
    piper_hi_voice: str = "hi_IN-priyamvada-medium"

    # Transports
    sip_host: str = field(default_factory=lambda: os.getenv("SIP_HOST", "127.0.0.1"))
    sip_port: int = field(default_factory=lambda: int(os.getenv("SIP_PORT", "5080")))
    rtp_port: int = field(default_factory=lambda: int(os.getenv("RTP_PORT", "10000")))
    audiosocket_host: str = field(default_factory=lambda: os.getenv("AUDIOSOCKET_HOST", "127.0.0.1"))
    audiosocket_port: int = field(default_factory=lambda: int(os.getenv("AUDIOSOCKET_PORT", "9092")))

    # Telemetry
    latency_log_path: Path = field(
        default_factory=lambda: Path(os.getenv("LATENCY_LOG_PATH", "logs/latency_runs.jsonl"))
    )
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.default_language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"DEFAULT_LANGUAGE must be one of {SUPPORTED_LANGUAGES}, got {self.default_language!r}")
        if self.english_voice_accent not in ("neutral", "indian"):
            raise ValueError(
                f"ENGLISH_VOICE_ACCENT must be 'neutral' or 'indian', got {self.english_voice_accent!r}"
            )
        if not (160 <= self.vad_min_silence_ms <= 300):
            raise ValueError(
                f"VAD_MIN_SILENCE_MS must be within [160, 300] ms, got {self.vad_min_silence_ms}"
            )
        if not (16 <= self.llm_max_tokens <= 120):
            raise ValueError(f"LLM_MAX_TOKENS must be within [16, 120], got {self.llm_max_tokens}")
        if self.hi_tts_backend not in ("piper", "kokoro"):
            raise ValueError(f"HI_TTS_BACKEND must be 'piper' or 'kokoro', got {self.hi_tts_backend!r}")

    def resolve_english_voice_id(self, male: bool = False) -> str:
        """Returns neutral non-Indian voice by default, or Indian-accented voice if configured."""
        if self.english_voice_accent == "indian":
            return self.kokoro_indian_voice
        return self.kokoro_neutral_male_voice if male else self.kokoro_neutral_voice
