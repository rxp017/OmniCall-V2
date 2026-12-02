"""
Language Selection, Code-Switching Normalization, and Lightweight LID (`v2/lid.py`).

Primary routing uses the per-call `language_hint` (`te`, `hi`, `en`) from the
HITAM student/parent roster. When unset (`None`), asynchronously evaluates the
first 1.5 s of caller speech on CPU via `speechbrain/lang-id-voxlingua107-ecapa`
(Apache-2.0, ~25 MB, 0 MB GPU VRAM).
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import SUPPORTED_LANGUAGES, SupportedLang

# Unicode block detectors
_RE_TELUGU = re.compile(r"[\u0C00-\u0C7F]")
_RE_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_RE_LATIN = re.compile(r"[A-Za-z]")

# Common Romanized Tenglish / Hinglish lexical markers for script-agnostic routing
_TENGLISH_MARKERS = frozenset(
    {
        "andi",
        "avunu",
        "sare",
        "cheppandi",
        "vastanu",
        "vasthanu",
        "repu",
        "malli",
        "tarvata",
        "taruvatha",
        "vaddu",
        "entha",
        "enduku",
        "eppudu",
        "namaskaram",
        "meeru",
        "babu",
        "ammayi",
        "kadu",
        "kaadu",
        "ledhu",
        "ledu",
    }
)
_HINGLISH_MARKERS = frozenset(
    {
        "haan",
        "hanji",
        "ji",
        "theek",
        "thik",
        "acha",
        "accha",
        "kal",
        "aayenge",
        "aaunga",
        "baad",
        "mein",
        "kijiye",
        "karo",
        "dobara",
        "boliye",
        "nahi",
        "galat",
        "kitna",
        "kab",
        "kyun",
        "kyo",
        "namaste",
    }
)


@dataclass(frozen=True)
class TranscriptLanguageProfile:
    """Script and code-switching metadata extracted from an ASR transcript."""

    detected_lang: SupportedLang
    has_telugu_script: bool
    has_devanagari_script: bool
    has_latin_script: bool
    is_code_switched: bool
    normalized_text: str


def normalize_multilingual_text(text: str) -> str:
    """NFC-normalizes Unicode text, strips zero-width joiners, and collapses whitespace."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("\u200c", "").replace("\u200d", "")
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def analyze_transcript_language(
    text: str, fallback_lang: SupportedLang = "te"
) -> TranscriptLanguageProfile:
    """Detects script mix and Tenglish / Hinglish code-switching in < 0.2 ms."""
    norm = normalize_multilingual_text(text)
    has_te = bool(_RE_TELUGU.search(norm))
    has_hi = bool(_RE_DEVANAGARI.search(norm))
    has_lat = bool(_RE_LATIN.search(norm))

    tokens = {
        tok.strip(".,?!।:;\"'()").lower()
        for tok in norm.split()
        if tok.strip(".,?!।:;\"'()")
    }
    te_hits = len(tokens & _TENGLISH_MARKERS)
    hi_hits = len(tokens & _HINGLISH_MARKERS)

    if has_te:
        lang: SupportedLang = "te"
    elif has_hi:
        lang = "hi"
    elif te_hits > hi_hits and te_hits > 0:
        lang = "te"
    elif hi_hits > te_hits and hi_hits > 0:
        lang = "hi"
    elif has_lat:
        lang = "en" if fallback_lang == "en" else fallback_lang
    else:
        lang = fallback_lang

    script_count = int(has_te) + int(has_hi) + int(has_lat)
    is_cs = script_count > 1 or (has_lat and (te_hits > 0 or hi_hits > 0))

    return TranscriptLanguageProfile(
        detected_lang=lang,
        has_telugu_script=has_te,
        has_devanagari_script=has_hi,
        has_latin_script=has_lat,
        is_code_switched=is_cs,
        normalized_text=norm,
    )


class VoxLingua107CPULID:
    """
    Lightweight spoken Language ID (`speechbrain/lang-id-voxlingua107-ecapa`, Apache-2.0).
    Loaded lazily on CPU (0 MB GPU VRAM) only when a call has `language_hint=None`.
    """

    REPO_ID = "speechbrain/lang-id-voxlingua107-ecapa"

    def __init__(self, cache_dir: Path, dry_run: bool = False) -> None:
        self.cache_dir = cache_dir
        self.dry_run = dry_run
        self._classifier = None

    def _ensure_loaded(self) -> None:
        if self.dry_run or self._classifier is not None:
            return
        from speechbrain.inference.classifiers import EncoderClassifier  # type: ignore[import-not-found]

        savedir = self.cache_dir / "voxlingua107_ecapa"
        self._classifier = EncoderClassifier.from_hparams(
            source=self.REPO_ID,
            savedir=str(savedir),
            run_opts={"device": "cpu"},
        )

    def identify_sync(
        self, audio_16k: np.ndarray, default_lang: SupportedLang = "te"
    ) -> SupportedLang:
        """Runs ECAPA-TDNN LID on up to the first 1.5 s (24,000 samples @ 16 kHz) of speech."""
        if audio_16k.size < 4000:
            return default_lang
        if self.dry_run:
            return default_lang

        self._ensure_loaded()
        import torch

        clip = audio_16k[:24000].astype(np.float32, copy=False)
        wav = torch.from_numpy(clip).unsqueeze(0)
        prediction = self._classifier.classify_batch(wav)  # type: ignore[union-attr]
        label_raw = str(prediction[3][0]).lower()  # e.g., "te: telugu", "hi: hindi", "en: english"
        iso_prefix = label_raw.split(":", 1)[0].strip()
        if iso_prefix in SUPPORTED_LANGUAGES:
            return iso_prefix  # type: ignore[return-value]
        return default_lang

    async def identify_async(
        self, audio_16k: np.ndarray, default_lang: SupportedLang = "te"
    ) -> SupportedLang:
        return await asyncio.to_thread(self.identify_sync, audio_16k, default_lang)


class LanguageRouter:
    """Resolves active call language using roster hint first, async LID second."""

    def __init__(
        self,
        cache_dir: Path,
        default_lang: SupportedLang = "te",
        dry_run: bool = False,
    ) -> None:
        self.default_lang = default_lang
        self._lid = VoxLingua107CPULID(cache_dir=cache_dir, dry_run=dry_run)

    async def resolve_language(
        self,
        language_hint: Optional[SupportedLang],
        initial_speech_16k: Optional[np.ndarray] = None,
    ) -> SupportedLang:
        if language_hint in SUPPORTED_LANGUAGES:
            return language_hint  # type: ignore[return-value]
        if initial_speech_16k is not None and initial_speech_16k.size >= 8000:
            return await self._lid.identify_async(initial_speech_16k, self.default_lang)
        return self.default_lang
