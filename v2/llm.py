"""
Local LLM Streaming Brain (`llama-server` / `llama.cpp`) + Audited Gemini Fallback (`v2/llm.py`).

Design Highlights:
1. Full GPU offload (`-ngl 99`), persistent KV slot reuse (`cache_prompt: true`,
   `id_slot: 0`) so the HITAM system prompt + student record (~220 tokens) stays
   pinned in GDDR6 KV cache across turns — only new caller tokens are prefilled!
2. Crisp `max_tokens` cap (default 55) + explicit system prompt rule to start
   every answer with a short 2-4 word clause + comma so TTS synthesis begins
   despite 2x-3x Indic script subword inflation.
3. Instant barge-in cancellation: checks `cancel_event` on every SSE chunk and
   closes the underlying HTTP socket immediately when bumped.
4. Optional Gemini fallback (`ENABLE_GEMINI_FALLBACK=false` by default): strictly
   disabled unless explicitly enabled AND `llama-server /health` is unreachable.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncGenerator, Dict, Generator, List, Optional

from .config import AttendanceCallContext, PipelineConfig, SupportedLang


@dataclass(frozen=True)
class LLMTokenEvent:
    token: str
    used_gemini_fallback: bool = False


def build_hitam_system_prompt(
    ctx: AttendanceCallContext, lang: SupportedLang
) -> str:
    """
    Builds a deterministic, prefix-cacheable system prompt for `llama-server` slot 0.
    Keeping the static persona + call record at the top guarantees 100% KV prefix hit.
    """
    lang_names = {"te": "Telugu (తెలుగు)", "hi": "Hindi (हिन्दी)", "en": "English"}
    target_lang = lang_names[lang]
    att_val = round(float(ctx.attendance_pct), 1)
    return (
        f"You are an official, polite academic telecalling assistant from {ctx.college_name} College, Hyderabad.\n"
        f"Call Context: Parent={ctx.parent_name}, Student={ctx.student_name}, Department={ctx.department}, "
        f"Current Attendance={att_val}% (below mandatory 75% requirement).\n"
        f"Rules:\n"
        f"1. Reply strictly in natural spoken {target_lang}. Understand Tenglish/Hinglish code-switching effortlessly.\n"
        f"2. Keep the entire reply to 1 or 2 crisp sentences (under 35 words total) suitable for a phone call.\n"
        f"3. Start with a short 2-3 word polite acknowledgement followed by a comma so speech synthesis starts immediately.\n"
        f"4. For medical leave, condonation, or shortage questions, advise visiting the {ctx.department} mentor/HOD at HITAM campus Mon-Sat 9:30 AM to 4:00 PM with supporting documents."
    )


class LlamaServerClient:
    """Zero-dependency HTTP/SSE streaming client for local `llama-server` (`llama.cpp`)."""

    def __init__(self, config: PipelineConfig) -> None:
        self.base_url = config.llama_server_url.rstrip("/")
        self.model_alias = config.llm_model_alias
        self.max_tokens = config.llm_max_tokens
        self.temperature = config.llm_temperature
        self.cache_prompt = config.llm_cache_prompt
        self.timeout_sec = config.llm_timeout_sec

    def healthcheck(self) -> bool:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                return int(resp.status) == 200
        except Exception:
            return False

    def stream_chat_sync(
        self,
        system_prompt: str,
        user_query: str,
        cancel_event: threading.Event,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, None]:
        """Streams SSE token deltas from `llama-server /v1/chat/completions`."""
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history[-4:])
        messages.append({"role": "user", "content": user_query})

        payload = json.dumps(
            {
                "model": self.model_alias,
                "messages": messages,
                "stream": True,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "cache_prompt": self.cache_prompt,
                "id_slot": 0,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=self.timeout_sec)
        try:
            for raw_line in resp:
                if cancel_event.is_set():
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content")
                    if tok:
                        yield str(tok)
        finally:
            try:
                resp.close()
            except Exception:
                pass


class AuditedGeminiFallbackAdapter:
    """
    Wraps v1 `brain_gemini.GeminiBrain` strictly when `ENABLE_GEMINI_FALLBACK=true`
    and local `llama-server` fails healthcheck. Never imported or initialized otherwise.
    """

    def __init__(self) -> None:
        self._brain = None

    def _ensure_loaded(self) -> None:
        if self._brain is not None:
            return
        sibling_omnicall = Path(__file__).resolve().parent.parent.parent / "omnicall"
        if sibling_omnicall.exists() and str(sibling_omnicall) not in sys.path:
            sys.path.insert(0, str(sibling_omnicall))
        from brain_gemini import GeminiBrain  # type: ignore[import-not-found]

        self._brain = GeminiBrain()

    def stream_sync(
        self, prompt: str, cancel_event: threading.Event
    ) -> Generator[str, None, None]:
        self._ensure_loaded()
        for chunk in self._brain.generate_stream(prompt):  # type: ignore[union-attr]
            if cancel_event.is_set():
                break
            if chunk:
                yield str(chunk)


class MockLLMStreamAdapter:
    """
    Deterministic mock token streamer for `--dry-run` and unit tests.
    Explicitly emits realistic subword-granularity Indic tokens (2x-3x tokens per
    word for Telugu/Hindi vs ~1.3x for English) so clause chunking and barge-in
    cancellation are tested accurately.
    """

    MOCK_SUBWORD_STREAMS: Dict[SupportedLang, List[str]] = {
        "te": [
            "అవు",
            "నండి",
            ", ",
            "మెడి",
            "కల్ ",
            "సర్టి",
            "ఫికెట్ ",
            "తీసు",
            "కొని ",
            "ఈ ",
            "వారం ",
            "HITAM ",
            "CSE ",
            "HOD ",
            "గారిని ",
            "కల",
            "వండి",
            ".",
        ],
        "hi": [
            "जी ",
            "हाँ",
            ", ",
            "आप ",
            "मेडि",
            "कल ",
            "सर्टि",
            "फिकेट ",
            "लेकर ",
            "सोम",
            "वार ",
            "से ",
            "शनि",
            "वार ",
            "कॉलेज ",
            "में ",
            "विभागा",
            "ध्यक्ष ",
            "से ",
            "मिल ",
            "सकते ",
            "हैं",
            "।",
        ],
        "en": [
            "Yes ",
            "of ",
            "course",
            ", ",
            "please ",
            "bring ",
            "the ",
            "medical ",
            "certificate ",
            "and ",
            "meet ",
            "the ",
            "CSE ",
            "mentor ",
            "at ",
            "HITAM ",
            "campus ",
            "this ",
            "week",
            ".",
        ],
    }

    def __init__(self, inter_token_delay_sec: float = 0.001) -> None:
        self.inter_token_delay_sec = inter_token_delay_sec

    def stream_tokens_sync(
        self,
        lang: SupportedLang,
        cancel_event: threading.Event,
    ) -> Generator[LLMTokenEvent, None, None]:
        import time

        pieces = self.MOCK_SUBWORD_STREAMS.get(lang, self.MOCK_SUBWORD_STREAMS["en"])
        for piece in pieces:
            if cancel_event.is_set():
                return
            if self.inter_token_delay_sec > 0:
                time.sleep(self.inter_token_delay_sec)
            if cancel_event.is_set():
                return
            yield LLMTokenEvent(token=piece, used_gemini_fallback=False)

    async def stream_tokens(
        self,
        lang: SupportedLang,
        cancel_event: threading.Event,
    ) -> AsyncGenerator[LLMTokenEvent, None]:
        pieces = self.MOCK_SUBWORD_STREAMS.get(lang, self.MOCK_SUBWORD_STREAMS["en"])
        for piece in pieces:
            if cancel_event.is_set():
                return
            if self.inter_token_delay_sec > 0:
                await asyncio.sleep(self.inter_token_delay_sec)
            if cancel_event.is_set():
                return
            yield LLMTokenEvent(token=piece, used_gemini_fallback=False)


class LocalLLMBrain:
    """
    Async streaming interface over `llama-server` with instant epoch cancellation
    and optional audited Gemini fallback.
    """

    def __init__(
        self,
        config: PipelineConfig,
        mock_inter_token_delay_sec: float = 0.001,
    ) -> None:
        self.config = config
        self._llama = LlamaServerClient(config)
        self._gemini = AuditedGeminiFallbackAdapter() if config.enable_gemini_fallback else None
        self._mock = MockLLMStreamAdapter(mock_inter_token_delay_sec) if config.dry_run else None

    def stream_reply_sync(
        self,
        user_query: str,
        context: AttendanceCallContext,
        lang: SupportedLang,
        cancel_event: threading.Event,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[LLMTokenEvent, None, None]:
        """Direct zero-event-loop streaming generator for low-jitter RTP worker threads & air-gapped dry-runs."""
        if self._mock is not None:
            yield from self._mock.stream_tokens_sync(lang=lang, cancel_event=cancel_event)
            return

        sys_prompt = build_hitam_system_prompt(context, lang)
        use_fallback = False
        if not self._llama.healthcheck():
            if self.config.enable_gemini_fallback and self._gemini is not None:
                use_fallback = True
            else:
                raise ConnectionError(
                    f"Local llama-server unreachable at {self.config.llama_server_url} "
                    "and ENABLE_GEMINI_FALLBACK=false."
                )

        if not use_fallback:
            for tok in self._llama.stream_chat_sync(sys_prompt, user_query, cancel_event, history):
                if cancel_event.is_set():
                    break
                yield LLMTokenEvent(token=tok, used_gemini_fallback=False)
        else:
            combined = f"{sys_prompt}\n\nCaller: {user_query}"
            for tok in self._gemini.stream_sync(combined, cancel_event):  # type: ignore[union-attr]
                if cancel_event.is_set():
                    break
                yield LLMTokenEvent(token=tok, used_gemini_fallback=True)

    async def stream_reply(
        self,
        user_query: str,
        context: AttendanceCallContext,
        lang: SupportedLang,
        cancel_event: threading.Event,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[LLMTokenEvent, None]:
        if self._mock is not None:
            async for ev in self._mock.stream_tokens(lang=lang, cancel_event=cancel_event):
                yield ev
            return

        sys_prompt = build_hitam_system_prompt(context, lang)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[object]] = asyncio.Queue()
        sentinel = object()

        def _producer() -> None:
            try:
                use_fallback = False
                if not self._llama.healthcheck():
                    if self.config.enable_gemini_fallback and self._gemini is not None:
                        use_fallback = True
                    else:
                        raise ConnectionError(
                            f"Local llama-server unreachable at {self.config.llama_server_url} "
                            "and ENABLE_GEMINI_FALLBACK=false."
                        )

                if not use_fallback:
                    for tok in self._llama.stream_chat_sync(
                        sys_prompt, user_query, cancel_event, history
                    ):
                        if cancel_event.is_set():
                            break
                        loop.call_soon_threadsafe(
                            queue.put_nowait, LLMTokenEvent(token=tok, used_gemini_fallback=False)
                        )
                else:
                    combined = f"{sys_prompt}\n\nCaller: {user_query}"
                    for tok in self._gemini.stream_sync(combined, cancel_event):  # type: ignore[union-attr]
                        if cancel_event.is_set():
                            break
                        loop.call_soon_threadsafe(
                            queue.put_nowait, LLMTokenEvent(token=tok, used_gemini_fallback=True)
                        )
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        threading.Thread(target=_producer, daemon=True).start()

        while True:
            if cancel_event.is_set():
                return
            item = await queue.get()
            if item is sentinel:
                return
            if isinstance(item, Exception):
                raise item
            yield item  # type: ignore[misc]
