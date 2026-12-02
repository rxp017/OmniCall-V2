"""
Unit tests for OmniCall v2 (zero GPU, zero network, zero model downloads).

Covers:
1. G.711 u-law pure-NumPy / audioop codec roundtrip & 8->16 kHz stateful FIR upsampler
2. ClauseChunker across Telugu (`te`), Hindi (`hi`), and English (`en`)
3. Deterministic HITAM <75% AttendanceFSM + Tenglish/Hinglish code-switching
4. Decline-state race condition & monotonic `turn_epoch` guard
5. Full-duplex Barge-In epoch cancellation (aborts active LLM/TTS & flushes RTP queue)
6. `ENGLISH_VOICE_ACCENT=neutral|indian` voice routing
7. End-to-end `--dry-run` JSONL `time.perf_counter_ns()` telemetry schema validation
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from v2.audio import (
    FrameChunker16k,
    StreamingUpsampler8kTo16k,
    float32_to_ulaw,
    ulaw_to_float32,
)
from v2.chunker import ClauseChunker
from v2.config import AttendanceCallContext, PipelineConfig
from v2.fsm import AttendanceFSM, CallerIntent, FSMState
from v2.pipeline import OmniCallV2Session
from v2.telemetry import TelemetryLogger
from v2.transport_sip import DryRunMemoryTransport
from v2.tts import FastTTSRouter


class TestOmniCallV2(unittest.TestCase):
    def test_ulaw_roundtrip_and_streaming_upsampler(self) -> None:
        t = np.arange(160, dtype=np.float32) / 8000.0
        sine_8k = 0.4 * np.sin(2.0 * np.pi * 300.0 * t)
        encoded = float32_to_ulaw(sine_8k)
        self.assertEqual(len(encoded), 160)
        decoded = ulaw_to_float32(encoded)
        self.assertEqual(decoded.shape, (160,))
        # G.711 u-law quantization SNR check (~38 dB -> max error < 0.025)
        self.assertLess(float(np.max(np.abs(sine_8k - decoded))), 0.03)

        upsampler = StreamingUpsampler8kTo16k()
        chunker = FrameChunker16k()
        frames_512 = []
        for _ in range(5):  # 5 * 160 = 800 samples @ 8k -> 1600 samples @ 16k -> three 512-sample frames
            up_16k = upsampler.process(decoded)
            self.assertEqual(up_16k.shape, (320,))
            frames_512.extend(chunker.push(up_16k))
        self.assertEqual(len(frames_512), 3)
        self.assertEqual(frames_512[0].shape, (512,))

    def test_clause_chunker_multilingual_and_comma_guard(self) -> None:
        # 1. Single-word comma ("Well, ") must NOT flush as a 1-word fragment; flushes once >=2 words or sentence end
        en_chunker = ClauseChunker(lang="en", max_words_en=6, min_words_on_comma=2)
        self.assertEqual(en_chunker.push_token("Well, "), [])
        out = en_chunker.push_token("yes sir, ")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].text, "Well, yes sir,")

        # 2. Telugu (`te`) 2-word polite opening + comma flushes immediately, and 5-word cap splits long unpunctuated runs
        te_chunker = ClauseChunker(lang="te", max_words_indic=5, min_words_on_comma=2)
        c1 = te_chunker.push_token("అవునండి ")
        self.assertEqual(c1, [])
        c2 = te_chunker.push_token("తప్పకుండా, ")
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0].text, "అవునండి తప్పకుండా,")

        # Push 5 Telugu words without punctuation -> flushes at 5 words
        for w in ["మీరు ", "ఈ ", "వారం ", "కళాశాలకు ", "వచ్చి "]:
            res = te_chunker.push_token(w)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].word_count, 5)

        # 3. Hindi danda `।` flushes immediately
        hi_chunker = ClauseChunker(lang="hi", max_words_indic=5)
        danda_out = hi_chunker.push_token("धन्यवाद जी। ")
        self.assertEqual(len(danda_out), 1)
        self.assertEqual(danda_out[0].text, "धन्यवाद जी।")

    def test_fsm_trilingual_and_decline_epoch_race_guard(self) -> None:
        ctx = AttendanceCallContext(
            parent_name="Ramesh",
            student_name="Karthik",
            attendance_pct=67.5,
            language_hint="te",
        )
        fsm = AttendanceFSM(ctx, lang="te")
        greeting = fsm.opening_greeting()
        self.assertIn("67.5", fsm._fmt("ATTENDANCE_NOTICE"))
        self.assertEqual(fsm.state, FSMState.GREETING)
        self.assertTrue(len(greeting) > 10)

        # Turn 1 (epoch 1): Tenglish parent confirmation -> ATTENDANCE_NOTICE -> WAIT_REPLY
        d1 = fsm.step("Avunu andi nenu father matladutunnanu", turn_epoch=1)
        self.assertTrue(d1.accepted)
        self.assertEqual(d1.intent, CallerIntent.CONFIRM_PARENT)
        self.assertEqual(d1.state_after, FSMState.WAIT_REPLY)
        self.assertFalse(d1.requires_llm)

        # Stale ASR transcript from epoch 1 or epoch 0 arriving late MUST be rejected
        stale = fsm.step("wrong number", turn_epoch=1)
        self.assertFalse(stale.accepted)
        self.assertTrue(stale.stale_epoch_rejected)
        self.assertEqual(fsm.state, FSMState.WAIT_REPLY)

        # Turn 2 (epoch 2): Free-form question -> routes to Local LLM
        d2 = fsm.step("Medical certificate eppudu ivvali?", turn_epoch=2)
        self.assertTrue(d2.accepted)
        self.assertEqual(d2.intent, CallerIntent.QUESTION)
        self.assertTrue(d2.requires_llm)

        # Turn 3 (epoch 3): DECLINE transitions to terminal GOODBYE; subsequent turns cannot reopen call!
        d3 = fsm.step("రాంగ్ నంబర్ కాల్ చేయకండి", turn_epoch=3)
        self.assertTrue(d3.accepted)
        self.assertEqual(d3.intent, CallerIntent.DECLINE)
        self.assertEqual(d3.state_after, FSMState.GOODBYE)
        self.assertTrue(d3.end_call)

        post_decline = fsm.step("అవునండి వస్తాను", turn_epoch=4)
        self.assertFalse(post_decline.accepted)
        self.assertTrue(post_decline.stale_epoch_rejected)
        self.assertEqual(fsm.state, FSMState.GOODBYE)

    def test_english_voice_accent_flag(self) -> None:
        cfg_neutral = PipelineConfig(dry_run=True, english_voice_accent="neutral")
        tts_neutral = FastTTSRouter(cfg_neutral)
        _, voice_neutral = tts_neutral.resolve_route("en")
        self.assertEqual(voice_neutral, "af_heart")

        cfg_indian = PipelineConfig(dry_run=True, english_voice_accent="indian")
        tts_indian = FastTTSRouter(cfg_indian)
        _, voice_indian = tts_indian.resolve_route("en")
        self.assertEqual(voice_indian, "hf_alpha")

        # Telugu & Hindi always use natural Indian voices regardless of ENGLISH_VOICE_ACCENT
        _, voice_te = tts_neutral.resolve_route("te")
        self.assertEqual(voice_te, "te_IN-padmavathi-medium")

    def test_barge_in_cancels_inflight_llm_and_flushes_playout(self) -> None:
        import time
        from v2.llm import LocalLLMBrain
        from v2.vad import VADEvent

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "latency_runs.jsonl"
            cfg = PipelineConfig(
                dry_run=True,
                default_language="te",
                latency_log_path=log_file,
            )
            ctx = AttendanceCallContext(language_hint="te")
            transport = DryRunMemoryTransport()
            transport.start()
            # Slow down mock LLM stream (25 ms/token) so barge-in interrupts mid-generation
            slow_llm = LocalLLMBrain(cfg, mock_inter_token_delay_sec=0.025)
            session = OmniCallV2Session(
                config=cfg,
                call_context=ctx,
                transport=transport,
                llm_brain=slow_llm,
                telemetry_logger=TelemetryLogger(log_file),
            )
            assert session.stt.mock_adapter is not None
            session.stt.mock_adapter.set_next_transcript("అటెండెన్స్ ఎందుకు తక్కువ ఉంది?")

            fake_utt = np.ones(16000, dtype=np.float32) * 0.1
            ev_end = VADEvent(
                kind="SPEECH_END",
                t_event_ns=1_000_000_000,
                speech_prob=0.05,
                frame_16k=np.zeros(512, dtype=np.float32),
                utterance_16k=fake_utt,
                t_last_voiced_ns=800_000_000,
                hangover_ms=200.0,
            )
            result_box = []

            def _worker() -> None:
                result_box.append(
                    session._handle_speech_end_sync(ev_end, t_rtp_resampled_ns=1_001_000_000)
                )

            t_worker = threading.Thread(target=_worker)
            t_worker.start()
            time.sleep(0.06)
            new_epoch = session.bump_epoch_and_cancel()
            t_worker.join(timeout=2.0)

            self.assertFalse(t_worker.is_alive())
            self.assertEqual(new_epoch, 1)
            self.assertEqual(len(result_box), 1)
            rec = result_box[0]
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertTrue(rec["barge_in_cancelled"])
            self.assertEqual(transport.queued_frame_count, 0)

            # Verify JSONL file written with valid nanosecond timestamps
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["metric_mode"], "DRY_RUN_MOCK")
            self.assertIn("t_vad_end", parsed["stamps_ns"])


if __name__ == "__main__":
    unittest.main()
