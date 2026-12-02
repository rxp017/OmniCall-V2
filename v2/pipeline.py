"""
Full-Duplex Streaming Voice Pipeline with Atomic `turn_epoch` Barge-In (`v2/pipeline.py`).

Coordinates:
- Inbound 8 kHz RTP / AudioSocket -> Stateful 8->16 kHz FIR Upsampler -> 32 ms Silero Chunker
- CPU Silero VAD (`SPEECH_START` -> atomic epoch bump + LLM/TTS cancel + RTP playout flush)
- Incremental partial STT during speech + bounded tail decode on `SPEECH_END`
- Hot-path deterministic HITAM <75% Attendance FSM (~1-2 ms, 0 LLM tokens)
- Local `llama-server` Q4_K_M SSE token stream -> ClauseChunker -> FastTTSRouter -> 8 kHz RTP
- Stage-by-stage `time.perf_counter_ns()` telemetry logged to `logs/latency_runs.jsonl`
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import FrameChunker16k, StreamingUpsampler8kTo16k
from .chunker import ClauseChunk, ClauseChunker
from .config import AttendanceCallContext, PipelineConfig, SupportedLang
from .fsm import AttendanceFSM, FSMDecision
from .lid import LanguageRouter, analyze_transcript_language
from .llm import LocalLLMBrain
from .stt import StreamingSTTRouter
from .telemetry import TelemetryLogger, TurnTelemetry, now_ns
from .transport_sip import AudioTransport, DryRunMemoryTransport
from .tts import FastTTSRouter
from .vad import SileroVADEndpoint, VADEvent, build_vad_backend


class OmniCallV2Session:
    """
    Per-call stateful full-duplex session with monotonic `turn_epoch` cancellation.
    """

    def __init__(
        self,
        config: PipelineConfig,
        call_context: AttendanceCallContext,
        transport: Optional[AudioTransport] = None,
        stt_router: Optional[StreamingSTTRouter] = None,
        llm_brain: Optional[LocalLLMBrain] = None,
        tts_router: Optional[FastTTSRouter] = None,
        telemetry_logger: Optional[TelemetryLogger] = None,
        call_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.context = call_context
        self.call_id = call_id or f"call-{uuid.uuid4().hex[:8]}"
        self.active_lang: SupportedLang = call_context.language_hint or config.default_language

        self.transport: AudioTransport = transport or DryRunMemoryTransport()
        self.upsampler = StreamingUpsampler8kTo16k()
        self.frame_chunker = FrameChunker16k()
        self.vad = SileroVADEndpoint(
            backend=build_vad_backend(config.models_cache_dir, dry_run=config.dry_run),
            min_silence_duration_ms=config.vad_min_silence_ms,
            speech_threshold=config.vad_speech_threshold,
            min_speech_duration_ms=config.vad_min_speech_ms,
        )
        self.lid_router = LanguageRouter(
            cache_dir=config.models_cache_dir,
            default_lang=config.default_language,
            dry_run=config.dry_run,
        )
        self.stt = stt_router or StreamingSTTRouter(config)
        self.fsm = AttendanceFSM(context=call_context, lang=self.active_lang)
        self.llm = llm_brain or LocalLLMBrain(config)
        self.tts = tts_router or FastTTSRouter(config)
        self.telemetry = telemetry_logger or TelemetryLogger(config.latency_log_path)

        # Atomic turn epoch & cancellation primitives
        self._epoch_lock = threading.Lock()
        self._turn_epoch: int = 0
        self._cancel_event = threading.Event()
        self._agent_playing: bool = False
        self._lid_resolved: bool = call_context.language_hint is not None
        self._lid_audio_buf = np.zeros((0,), dtype=np.float32)
        self._history: List[Dict[str, str]] = []
        self.logged_records: List[Dict[str, Any]] = []

    @property
    def turn_epoch(self) -> int:
        with self._epoch_lock:
            return self._turn_epoch

    def bump_epoch_and_cancel(self) -> int:
        """
        Atomically increments `turn_epoch`, signals active LLM/TTS coroutines to
        abort immediately, locks out stale FSM mutations, and flushes RTP playout.
        """
        with self._epoch_lock:
            self._turn_epoch += 1
            new_epoch = self._turn_epoch
            old_cancel = self._cancel_event
            self._cancel_event = threading.Event()

        old_cancel.set()
        self._agent_playing = False
        self.fsm.invalidate_below_epoch(new_epoch)
        if hasattr(self.transport, "invalidate_epochs_below"):
            self.transport.invalidate_epochs_below(new_epoch)  # type: ignore[attr-defined]
        else:
            self.transport.flush_playout()
        return new_epoch

    def current_cancel_event(self) -> threading.Event:
        with self._epoch_lock:
            return self._cancel_event

    def play_opening_greeting_sync(self) -> int:
        """Zero-event-loop opening HITAM GREETING synthesis & RTP enqueue."""
        epoch = self.turn_epoch
        greeting_text = self.fsm.opening_greeting(self.active_lang)
        chunker = ClauseChunker(
            lang=self.active_lang,
            max_words_en=self.config.clause_max_words_en,
            max_words_indic=self.config.clause_max_words_indic,
            min_words_on_comma=self.config.clause_min_words_on_comma,
        )
        clauses: List[ClauseChunk] = []
        for word in greeting_text.split(" "):
            clauses.extend(chunker.push_token(word + " "))
        tail = chunker.flush()
        if tail is not None:
            clauses.append(tail)

        total_frames = 0
        self._agent_playing = True
        cancel_ev = self.current_cancel_event()
        for cl in clauses:
            if self.turn_epoch != epoch or cancel_ev.is_set():
                break
            synth = self.tts.synthesize_clause_sync(cl.text, self.active_lang)
            if self.turn_epoch != epoch or cancel_ev.is_set():
                break
            total_frames += self.transport.enqueue_outbound_audio(
                synth.audio_f32, synth.sample_rate, epoch
            )
        return total_frames

    def ingest_8k_frame_sync(
        self, frame_8k: np.ndarray, t_rx_ns: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Direct zero-socketpair streaming ingress for RTP threads and `--dry-run`."""
        samples_16k = self.upsampler.process(frame_8k)
        frames_512 = self.frame_chunker.push(samples_16k)
        t_resampled_ns = now_ns()
        completed_records: List[Dict[str, Any]] = []

        for frame in frames_512:
            events = self.vad.process_frame(frame, t_frame_ns=t_rx_ns)
            for ev in events:
                if ev.kind == "SPEECH_START":
                    self.bump_epoch_and_cancel()
                    self.stt.reset_stream()
                    self._lid_audio_buf = np.zeros((0,), dtype=np.float32)
                elif ev.kind == "SPEECH_CHUNK":
                    self.stt.accept_speech_chunk(ev.frame_16k, self.active_lang)
                    if not self._lid_resolved:
                        self._lid_audio_buf = np.concatenate((self._lid_audio_buf, ev.frame_16k))
                        if self._lid_audio_buf.size >= 24000:
                            self.active_lang = self.lid_router._lid.identify_sync(
                                self._lid_audio_buf, self.config.default_language
                            )
                            self._lid_resolved = True
                elif ev.kind == "SPEECH_END":
                    rec = self._handle_speech_end_sync(ev, t_rtp_resampled_ns=t_resampled_ns)
                    if rec is not None:
                        completed_records.append(rec)
        return completed_records

    def _handle_speech_end_sync(
        self, vad_ev: VADEvent, t_rtp_resampled_ns: int
    ) -> Optional[Dict[str, Any]]:
        my_epoch = self.turn_epoch
        cancel_ev = self.current_cancel_event()
        metric_mode = "DRY_RUN_MOCK" if self.config.dry_run else "MEASURED"

        telem = TurnTelemetry(
            call_id=self.call_id,
            turn_epoch=my_epoch,
            language=self.active_lang,
            metric_mode=metric_mode,
            fsm_state_before=self.fsm.state.value,
            english_voice_accent=self.config.english_voice_accent,
            t_last_voiced=vad_ev.t_last_voiced_ns,
            t_vad_end=vad_ev.t_event_ns,
            t_rtp_resampled=max(vad_ev.t_event_ns, t_rtp_resampled_ns),
            vad_hangover_configured_ms=self.config.vad_min_silence_ms,
        )

        if self.config.enable_backchannel:
            bc_clip = self.tts.get_backchannel_clip(self.active_lang)
            if bc_clip is not None and self.turn_epoch == my_epoch:
                self.transport.enqueue_outbound_audio(
                    bc_clip.audio_f32, bc_clip.sample_rate, my_epoch
                )
                telem.backchannel_played = True

        stt_res = self.stt.finalize_utterance(vad_ev.utterance_16k, self.active_lang)
        telem.t_stt_done = now_ns()
        telem.extra["transcript"] = stt_res.text
        telem.extra["stt_backend"] = stt_res.backend_name
        telem.extra["stt_tail_decoded_sec"] = round(stt_res.tail_decoded_sec, 3)

        if self.turn_epoch != my_epoch or cancel_ev.is_set():
            telem.route = "cancelled"
            telem.barge_in_cancelled = True
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        lang_profile = analyze_transcript_language(stt_res.text, fallback_lang=self.active_lang)
        if self.context.language_hint is None:
            self.active_lang = lang_profile.detected_lang
            telem.language = self.active_lang
        telem.extra["code_switched"] = lang_profile.is_code_switched

        decision: FSMDecision = self.fsm.step(
            transcript=stt_res.text,
            turn_epoch=my_epoch,
            lang=self.active_lang,
        )
        telem.intent = decision.intent.value
        telem.fsm_state_after = decision.state_after.value

        if not decision.accepted:
            telem.route = "cancelled"
            telem.barge_in_cancelled = decision.stale_epoch_rejected
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        if not decision.requires_llm and decision.scripted_reply:
            telem.route = "fsm"
            telem.t_fsm_or_llm_ttft = now_ns()
            chunker = ClauseChunker(
                lang=self.active_lang,
                max_words_en=self.config.clause_max_words_en,
                max_words_indic=self.config.clause_max_words_indic,
                min_words_on_comma=self.config.clause_min_words_on_comma,
            )
            self._agent_playing = True
            for word in decision.scripted_reply.split(" "):
                if self.turn_epoch != my_epoch or cancel_ev.is_set():
                    telem.barge_in_cancelled = True
                    break
                for cl in chunker.push_token(word + " "):
                    self._dispatch_clause_to_tts_sync(cl, my_epoch, cancel_ev, telem)
            tail = chunker.flush()
            if tail is not None and self.turn_epoch == my_epoch and not cancel_ev.is_set():
                self._dispatch_clause_to_tts_sync(tail, my_epoch, cancel_ev, telem)
            telem.extra["assistant_reply"] = decision.scripted_reply
            self._history.append({"role": "user", "content": stt_res.text})
            self._history.append({"role": "assistant", "content": decision.scripted_reply})
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        telem.route = "llm_local"
        chunker = ClauseChunker(
            lang=self.active_lang,
            max_words_en=self.config.clause_max_words_en,
            max_words_indic=self.config.clause_max_words_indic,
            min_words_on_comma=self.config.clause_min_words_on_comma,
        )
        reply_fragments: List[str] = []
        self._agent_playing = True

        for tok_ev in self.llm.stream_reply_sync(
            user_query=stt_res.text,
            context=self.context,
            lang=self.active_lang,
            cancel_event=cancel_ev,
            history=self._history,
        ):
            if self.turn_epoch != my_epoch or cancel_ev.is_set():
                telem.barge_in_cancelled = True
                telem.route = "cancelled"
                break
            if telem.t_fsm_or_llm_ttft is None:
                telem.t_fsm_or_llm_ttft = now_ns()
            if tok_ev.used_gemini_fallback:
                telem.gemini_fallback_used = True
                telem.route = "llm_gemini_fallback"
            reply_fragments.append(tok_ev.token)
            for cl in chunker.push_token(tok_ev.token):
                self._dispatch_clause_to_tts_sync(cl, my_epoch, cancel_ev, telem)
                if self.turn_epoch != my_epoch or cancel_ev.is_set():
                    telem.barge_in_cancelled = True
                    telem.route = "cancelled"
                    break

        if self.turn_epoch == my_epoch and not cancel_ev.is_set():
            final_cl = chunker.flush()
            if final_cl is not None:
                self._dispatch_clause_to_tts_sync(final_cl, my_epoch, cancel_ev, telem)
            full_reply = "".join(reply_fragments).strip()
            if full_reply:
                self._history.append({"role": "user", "content": stt_res.text})
                self._history.append({"role": "assistant", "content": full_reply})
                telem.extra["assistant_reply"] = full_reply
        else:
            telem.barge_in_cancelled = True
            telem.route = "cancelled"

        rec = self.telemetry.write(telem)
        self.logged_records.append(rec)
        return rec

    def _dispatch_clause_to_tts_sync(
        self,
        clause: ClauseChunk,
        my_epoch: int,
        cancel_ev: threading.Event,
        telem: TurnTelemetry,
    ) -> None:
        if telem.t_first_clause is None:
            telem.t_first_clause = now_ns()
            telem.first_clause_words = clause.word_count
            telem.first_clause_tokens = clause.token_count
        if self.turn_epoch != my_epoch or cancel_ev.is_set():
            telem.barge_in_cancelled = True
            return
        synth = self.tts.synthesize_clause_sync(clause.text, self.active_lang)
        if self.turn_epoch != my_epoch or cancel_ev.is_set():
            telem.barge_in_cancelled = True
            return
        if telem.t_tts_first_chunk is None:
            telem.t_tts_first_chunk = now_ns()
            telem.extra["tts_backend"] = synth.backend_name
            telem.extra["tts_voice_id"] = synth.voice_id
        frames_sent = self.transport.enqueue_outbound_audio(
            synth.audio_f32, synth.sample_rate, my_epoch
        )
        if frames_sent > 0 and telem.t_playout_sent is None:
            telem.t_playout_sent = now_ns()

    async def play_opening_greeting(self) -> int:
        """Synthesizes and streams the initial HITAM GREETING clauses when call connects."""
        epoch = self.turn_epoch
        greeting_text = self.fsm.opening_greeting(self.active_lang)
        chunker = ClauseChunker(
            lang=self.active_lang,
            max_words_en=self.config.clause_max_words_en,
            max_words_indic=self.config.clause_max_words_indic,
            min_words_on_comma=self.config.clause_min_words_on_comma,
        )
        clauses: List[ClauseChunk] = []
        for word in greeting_text.split(" "):
            clauses.extend(chunker.push_token(word + " "))
        tail = chunker.flush()
        if tail is not None:
            clauses.append(tail)

        total_frames = 0
        self._agent_playing = True
        cancel_ev = self.current_cancel_event()
        for cl in clauses:
            if self.turn_epoch != epoch or cancel_ev.is_set():
                break
            synth = await self.tts.synthesize_clause_async(cl.text, self.active_lang, cancel_ev)
            if synth is None or self.turn_epoch != epoch:
                break
            total_frames += self.transport.enqueue_outbound_audio(
                synth.audio_f32, synth.sample_rate, epoch
            )
        return total_frames

    async def ingest_8k_frame(
        self, frame_8k: np.ndarray, t_rx_ns: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Feeds a 10-20 ms 8 kHz float32 RTP/AudioSocket frame into the streaming
        upsampler -> 32 ms Silero VAD -> partial STT / end-of-turn pipeline.
        """
        samples_16k = self.upsampler.process(frame_8k)
        return await self.ingest_16k_samples(samples_16k, t_rx_ns=t_rx_ns)

    async def ingest_16k_samples(
        self, samples_16k: np.ndarray, t_rx_ns: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        frames_512 = self.frame_chunker.push(samples_16k)
        t_resampled_ns = now_ns()
        completed_records: List[Dict[str, Any]] = []

        for frame in frames_512:
            events = self.vad.process_frame(frame, t_frame_ns=t_rx_ns)
            for ev in events:
                if ev.kind == "SPEECH_START":
                    # Immediate barge-in cancellation + epoch bump!
                    self.bump_epoch_and_cancel()
                    self.stt.reset_stream()
                    self._lid_audio_buf = np.zeros((0,), dtype=np.float32)

                elif ev.kind == "SPEECH_CHUNK":
                    self.stt.accept_speech_chunk(ev.frame_16k, self.active_lang)
                    if not self._lid_resolved:
                        self._lid_audio_buf = np.concatenate((self._lid_audio_buf, ev.frame_16k))
                        if self._lid_audio_buf.size >= 24000:  # 1.5 s @ 16 kHz
                            self.active_lang = await self.lid_router.resolve_language(
                                None, self._lid_audio_buf
                            )
                            self._lid_resolved = True

                elif ev.kind == "SPEECH_END":
                    rec = await self._handle_speech_end(ev, t_rtp_resampled_ns=t_resampled_ns)
                    if rec is not None:
                        completed_records.append(rec)

        return completed_records

    async def _handle_speech_end(
        self, vad_ev: VADEvent, t_rtp_resampled_ns: int
    ) -> Optional[Dict[str, Any]]:
        my_epoch = self.turn_epoch
        cancel_ev = self.current_cancel_event()
        metric_mode = "DRY_RUN_MOCK" if self.config.dry_run else "MEASURED"

        telem = TurnTelemetry(
            call_id=self.call_id,
            turn_epoch=my_epoch,
            language=self.active_lang,
            metric_mode=metric_mode,
            fsm_state_before=self.fsm.state.value,
            english_voice_accent=self.config.english_voice_accent,
            t_last_voiced=vad_ev.t_last_voiced_ns,
            t_vad_end=vad_ev.t_event_ns,
            t_rtp_resampled=max(vad_ev.t_event_ns, t_rtp_resampled_ns),
            vad_hangover_configured_ms=self.config.vad_min_silence_ms,
        )

        # Optional pre-synthesized backchannel (disabled by default; NEVER stamps t_playout_sent!)
        if self.config.enable_backchannel:
            bc_clip = self.tts.get_backchannel_clip(self.active_lang)
            if bc_clip is not None and self.turn_epoch == my_epoch:
                self.transport.enqueue_outbound_audio(
                    bc_clip.audio_f32, bc_clip.sample_rate, my_epoch
                )
                telem.backchannel_played = True

        # 1. Finalize bounded STT tail
        stt_res = await asyncio.to_thread(
            self.stt.finalize_utterance, vad_ev.utterance_16k, self.active_lang
        )
        telem.t_stt_done = now_ns()
        telem.extra["transcript"] = stt_res.text
        telem.extra["stt_backend"] = stt_res.backend_name
        telem.extra["stt_tail_decoded_sec"] = round(stt_res.tail_decoded_sec, 3)

        if self.turn_epoch != my_epoch or cancel_ev.is_set():
            telem.route = "cancelled"
            telem.barge_in_cancelled = True
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        # Detect code-switching / dynamic script hints if no roster language hint was pinned
        lang_profile = analyze_transcript_language(stt_res.text, fallback_lang=self.active_lang)
        if self.context.language_hint is None:
            self.active_lang = lang_profile.detected_lang
            telem.language = self.active_lang
        telem.extra["code_switched"] = lang_profile.is_code_switched

        # 2. Evaluate Deterministic FSM Hot-Path
        decision: FSMDecision = self.fsm.step(
            transcript=stt_res.text,
            turn_epoch=my_epoch,
            lang=self.active_lang,
        )
        telem.intent = decision.intent.value
        telem.fsm_state_after = decision.state_after.value

        if not decision.accepted:
            telem.route = "cancelled"
            telem.barge_in_cancelled = decision.stale_epoch_rejected
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        # 3A. Hot-Path Scripted FSM Reply (0 LLM tokens!)
        if not decision.requires_llm and decision.scripted_reply:
            telem.route = "fsm"
            telem.t_fsm_or_llm_ttft = now_ns()
            await self._synthesize_and_stream_text(
                full_text=decision.scripted_reply,
                my_epoch=my_epoch,
                cancel_ev=cancel_ev,
                telem=telem,
            )
            self._history.append({"role": "user", "content": stt_res.text})
            self._history.append({"role": "assistant", "content": decision.scripted_reply})
            rec = self.telemetry.write(telem)
            self.logged_records.append(rec)
            return rec

        # 3B. Free-Form Parent Question -> Local `llama-server` Streaming -> ClauseChunker -> FastTTS
        telem.route = "llm_local"
        chunker = ClauseChunker(
            lang=self.active_lang,
            max_words_en=self.config.clause_max_words_en,
            max_words_indic=self.config.clause_max_words_indic,
            min_words_on_comma=self.config.clause_min_words_on_comma,
        )
        reply_fragments: List[str] = []
        self._agent_playing = True

        async for tok_ev in self.llm.stream_reply(
            user_query=stt_res.text,
            context=self.context,
            lang=self.active_lang,
            cancel_event=cancel_ev,
            history=self._history,
        ):
            if self.turn_epoch != my_epoch or cancel_ev.is_set():
                telem.barge_in_cancelled = True
                telem.route = "cancelled"
                break

            if telem.t_fsm_or_llm_ttft is None:
                telem.t_fsm_or_llm_ttft = now_ns()
            if tok_ev.used_gemini_fallback:
                telem.gemini_fallback_used = True
                telem.route = "llm_gemini_fallback"

            reply_fragments.append(tok_ev.token)
            ready_clauses = chunker.push_token(tok_ev.token)
            for cl in ready_clauses:
                await self._dispatch_clause_to_tts(cl, my_epoch, cancel_ev, telem)
                if self.turn_epoch != my_epoch or cancel_ev.is_set():
                    telem.barge_in_cancelled = True
                    telem.route = "cancelled"
                    break

        if self.turn_epoch == my_epoch and not cancel_ev.is_set():
            final_cl = chunker.flush()
            if final_cl is not None:
                await self._dispatch_clause_to_tts(final_cl, my_epoch, cancel_ev, telem)
            full_reply = "".join(reply_fragments).strip()
            if full_reply:
                self._history.append({"role": "user", "content": stt_res.text})
                self._history.append({"role": "assistant", "content": full_reply})
                telem.extra["assistant_reply"] = full_reply
        else:
            telem.barge_in_cancelled = True
            telem.route = "cancelled"

        rec = self.telemetry.write(telem)
        self.logged_records.append(rec)
        return rec

    async def _synthesize_and_stream_text(
        self,
        full_text: str,
        my_epoch: int,
        cancel_ev: threading.Event,
        telem: TurnTelemetry,
    ) -> None:
        chunker = ClauseChunker(
            lang=self.active_lang,
            max_words_en=self.config.clause_max_words_en,
            max_words_indic=self.config.clause_max_words_indic,
            min_words_on_comma=self.config.clause_min_words_on_comma,
        )
        self._agent_playing = True
        for word in full_text.split(" "):
            if self.turn_epoch != my_epoch or cancel_ev.is_set():
                telem.barge_in_cancelled = True
                return
            for cl in chunker.push_token(word + " "):
                await self._dispatch_clause_to_tts(cl, my_epoch, cancel_ev, telem)
        tail = chunker.flush()
        if tail is not None and self.turn_epoch == my_epoch and not cancel_ev.is_set():
            await self._dispatch_clause_to_tts(tail, my_epoch, cancel_ev, telem)
        telem.extra["assistant_reply"] = full_text

    async def _dispatch_clause_to_tts(
        self,
        clause: ClauseChunk,
        my_epoch: int,
        cancel_ev: threading.Event,
        telem: TurnTelemetry,
    ) -> None:
        if telem.t_first_clause is None:
            telem.t_first_clause = now_ns()
            telem.first_clause_words = clause.word_count
            telem.first_clause_tokens = clause.token_count

        synth = await self.tts.synthesize_clause_async(
            clause.text, self.active_lang, cancel_event=cancel_ev
        )
        if synth is None or self.turn_epoch != my_epoch or cancel_ev.is_set():
            telem.barge_in_cancelled = True
            return

        if telem.t_tts_first_chunk is None:
            telem.t_tts_first_chunk = now_ns()
            telem.extra["tts_backend"] = synth.backend_name
            telem.extra["tts_voice_id"] = synth.voice_id

        frames_sent = self.transport.enqueue_outbound_audio(
            synth.audio_f32, synth.sample_rate, my_epoch
        )
        if frames_sent > 0 and telem.t_playout_sent is None:
            telem.t_playout_sent = now_ns()
