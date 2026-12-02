"""
Streaming Token-to-Clause Chunker (`v2/chunker.py`).

Flushes buffered LLM tokens immediately to the low-latency TTS router on:
1. Terminal sentence punctuation `[.?!।\n]` (always flushes immediately if >= 1 word),
2. Clause comma/semicolon `[,;:]` when buffered word count >= `min_words_on_comma` (2), OR
3. Buffered word count reaching `max_words` (`6` for English, `5` for Telugu/Hindi
   to compensate for 2x-3x Indic script subword token inflation).

Never emits empty or whitespace-only fragments, and avoids 1-word comma stutters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .config import SupportedLang

_RE_SENTENCE_END = re.compile(r"[.?!।\n]")
_RE_CLAUSE_PUNCT = re.compile(r"[,;:]")


def _count_words(text: str) -> int:
    return len([w for w in text.strip().split() if w.strip(".,?!।;:\"'()[]")])


@dataclass(frozen=True)
class ClauseChunk:
    text: str
    word_count: int
    token_count: int
    is_final: bool = False


class ClauseChunker:
    """Stateful token-stream clause splitter tuned for te/hi/en telecalling."""

    def __init__(
        self,
        lang: SupportedLang = "te",
        max_words_en: int = 6,
        max_words_indic: int = 5,
        min_words_on_comma: int = 2,
    ) -> None:
        self.lang = lang
        self.max_words = max_words_en if lang == "en" else max_words_indic
        self.min_words_on_comma = max(2, min_words_on_comma)
        self._buffer: str = ""
        self._tokens_in_clause: int = 0

    def reset(self) -> None:
        self._buffer = ""
        self._tokens_in_clause = 0

    def push_token(self, token_text: str) -> List[ClauseChunk]:
        """Feeds one streamed LLM token and returns 0..N ready `ClauseChunk`s."""
        if not token_text:
            return []

        self._buffer += token_text
        self._tokens_in_clause += 1
        emitted: List[ClauseChunk] = []

        while True:
            buf = self._buffer
            if not buf.strip():
                break

            # 1. Check earliest terminal sentence boundary `[.?!।\n]`
            m_sent = _RE_SENTENCE_END.search(buf)
            if m_sent is not None:
                cut = m_sent.end()
                head = buf[:cut].strip()
                wc = _count_words(head)
                if wc >= 1:
                    emitted.append(
                        ClauseChunk(
                            text=head,
                            word_count=wc,
                            token_count=max(1, self._tokens_in_clause),
                            is_final=False,
                        )
                    )
                    self._buffer = buf[cut:].lstrip()
                    self._tokens_in_clause = 0
                    continue

            # 2. Check clause comma/semicolon `[,;:]` — find earliest delimiter with >= `min_words_on_comma`
            matched_comma = False
            for m_comma in _RE_CLAUSE_PUNCT.finditer(buf):
                cut = m_comma.end()
                head = buf[:cut].strip()
                wc = _count_words(head)
                if wc >= self.min_words_on_comma:
                    emitted.append(
                        ClauseChunk(
                            text=head,
                            word_count=wc,
                            token_count=max(1, self._tokens_in_clause),
                            is_final=False,
                        )
                    )
                    self._buffer = buf[cut:].lstrip()
                    self._tokens_in_clause = 0
                    matched_comma = True
                    break
            if matched_comma:
                continue

            # 3. Check hard word-count ceiling (`6` en / `5` te & hi) — split only on completed word boundary!
            # Trailing whitespace confirms the Nth word is complete and wasn't cut mid-subword.
            if buf[-1].isspace():
                words = buf.strip().split()
                if len(words) >= self.max_words:
                    head_words = words[: self.max_words]
                    tail_words = words[self.max_words :]
                    head = " ".join(head_words)
                    emitted.append(
                        ClauseChunk(
                            text=head,
                            word_count=len(head_words),
                            token_count=max(1, self._tokens_in_clause),
                            is_final=False,
                        )
                    )
                    self._buffer = (" ".join(tail_words) + " ") if tail_words else ""
                    self._tokens_in_clause = 0
                    continue

            break

        return emitted

    def flush(self) -> Optional[ClauseChunk]:
        """Flushes any remaining trailing text when the LLM stream completes."""
        tail = self._buffer.strip()
        toks = self._tokens_in_clause
        self._buffer = ""
        self._tokens_in_clause = 0
        if not tail:
            return None
        wc = _count_words(tail)
        if wc == 0:
            return None
        return ClauseChunk(
            text=tail,
            word_count=wc,
            token_count=max(1, toks),
            is_final=True,
        )
