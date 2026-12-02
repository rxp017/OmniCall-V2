"""
Unified CLI Entrypoint & Safe Local `--dry-run` Verifier (`v2/cli.py`).

Usage:
  1. Safe zero-GPU / zero-download verification across te, hi, en:
     `python -m v2.cli --dry-run`
  2. Live MicroSIP full-duplex SIP/RTP server (on RTX 3070 host):
     `python -m v2.cli --transport sip --lang te`
  3. Live Asterisk AudioSocket TCP server (on RTX 3070 host):
     `python -m v2.cli --transport audiosocket --lang hi`
  4. Offline FP32 -> FP16 ONNX converter for cached IndicConformer-600M:
     `python -m v2.cli --convert-stt-fp16`
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .audio import float32_to_ulaw, ulaw_to_float32
from .config import AttendanceCallContext, PipelineConfig, SupportedLang
from .pipeline import OmniCallV2Session
from .stt import convert_indic_conformer_to_fp16, resolve_cached_hf_snapshot
from .transport_sip import (
    AsteriskAudioSocketTransport,
    DryRunMemoryTransport,
    SIPRTPTransport,
)


def _configure_utf8_console() -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
            except Exception:
                pass


def _make_synthetic_8k_utterance(
    voiced_ms: int = 640, silence_ms: int = 260
) -> List[np.ndarray]:
    """
    Generates realistic 20 ms (160-sample @ 8 kHz) G.711 u-law roundtripped frames:
    `voiced_ms` of 220 Hz speech-band tone followed by `silence_ms` of silence so
    the streaming resampler, Silero VAD endpoint, and hangover timer run end-to-end.
    """
    frames: List[np.ndarray] = []
    n_voiced_pkts = max(1, voiced_ms // 20)
    n_silence_pkts = max(1, silence_ms // 20)

    for i in range(n_voiced_pkts):
        t = (np.arange(160, dtype=np.float32) + i * 160) / 8000.0
        tone = 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
        # Roundtrip through real G.711 u-law encoder/decoder to verify SIP codec fidelity
        ulaw = float32_to_ulaw(tone)
        frames.append(ulaw_to_float32(ulaw))

    silence = ulaw_to_float32(b"\xff" * 160)
    for _ in range(n_silence_pkts):
        frames.append(silence.copy())

    return frames


def run_dry_run_suite(config: PipelineConfig) -> int:
    """
    Executes deterministic multi-turn mock calls across Telugu (`te`), Hindi (`hi`),
    and English (`en`) — exercising FSM hot-path, Local LLM clause streaming,
    `ENGLISH_VOICE_ACCENT`, live barge-in cancellation, and JSONL telemetry.
    """
    config.dry_run = True
    print("=" * 76)
    print("  OMNICALL v2 — SAFE LOCAL DRY-RUN VERIFICATION (ZERO GPU / ZERO DOWNLOADS)")
    print("=" * 76)
    print(f"  English Voice Accent : {config.english_voice_accent} -> {config.resolve_english_voice_id()}")
    print(f"  VAD Min Silence (ms) : {config.vad_min_silence_ms} ms")
    print(f"  Gemini Fallback      : {config.enable_gemini_fallback}")
    print(f"  Backchannel Enabled  : {config.enable_backchannel}")
    print(f"  Telemetry Log Path   : {config.latency_log_path}")
    print("-" * 76)

    scenarios: List[Tuple[SupportedLang, str, str, float, List[Tuple[str, str]]]] = [
        (
            "te",
            "Ramesh Reddy",
            "Karthik Reddy",
            66.4,
            [
                ("FSM_CONFIRM", "అవునండి నేను కార్తీక్ తండ్రిని మాట్లాడుతున్నాను"),
                ("LLM_QUESTION", "అటెండెన్స్ ఎందుకు తక్కువ ఉంది మెడికల్ సర్టిఫికెట్ ఇవ్వొచ్చా?"),
                ("FSM_ACK", "సరే అండి ఈ వారం కళాశాలకు వస్తాను"),
            ],
        ),
        (
            "hi",
            "Suresh Sharma",
            "Aarav Sharma",
            69.0,
            [
                ("FSM_CONFIRM_HINGLISH", "Haan ji main Aarav ka father bol raha hoon"),
                ("LLM_QUESTION", "उपस्थिति कम क्यों है और मेडिकल सर्टिफिकेट कब जमा करें?"),
                ("FSM_CALLBACK", "अभी मीटिंग में हूँ बाद में कॉल कीजिए"),
            ],
        ),
        (
            "en",
            "Anita Rao",
            "Meera Rao",
            71.2,
            [
                ("FSM_CONFIRM", "Yes speaking"),
                ("LLM_QUESTION", "Why is her attendance below 75 percent and whom should we meet?"),
                ("FSM_DECLINE", "Sorry wrong number please do not call"),
            ],
        ),
    ]

    total_turns_logged = 0

    for lang, parent_name, student_name, att_pct, turns in scenarios:
        ctx = AttendanceCallContext(
            parent_name=parent_name,
            student_name=student_name,
            attendance_pct=att_pct,
            department="CSE",
            language_hint=lang,
        )
        transport = DryRunMemoryTransport()
        transport.start()
        session = OmniCallV2Session(config=config, call_context=ctx, transport=transport)

        greet_frames = session.play_opening_greeting_sync()
        print(
            f"\n[{lang.upper()}] Call {session.call_id} | Student={student_name} ({att_pct}%) "
            f"| Opening Greeting RTP Frames={greet_frames}"
        )

        for label, utterance_text in turns:
            assert session.stt.mock_adapter is not None
            session.stt.mock_adapter.set_next_transcript(utterance_text)

            for pkt_8k in _make_synthetic_8k_utterance(voiced_ms=640, silence_ms=260):
                records = session.ingest_8k_frame_sync(pkt_8k)
                for rec in records:
                    total_turns_logged += 1
                    st = rec["stages_ms"]
                    print(
                        f"  -> [{label}] epoch={rec['turn_epoch']} route={rec['route']} "
                        f"intent={rec['intent']} state={rec['fsm_state_before']}->{rec['fsm_state_after']} "
                        f"| STT={st['stt_tail_ms']}ms Brain={st['fsm_or_llm_ttft_ms']}ms "
                        f"TTS={st['tts_first_chunk_ms']}ms Playout={st['playout_dispatch_ms']}ms"
                    )

        # Demonstrate live Barge-In epoch bump & playout queue flush
        pre_epoch = session.turn_epoch
        transport.enqueue_outbound_audio(np.ones(1600, dtype=np.float32) * 0.1, 8000, pre_epoch)
        assert transport.queued_frame_count > 0
        # Feed 8 voiced 20ms packets (160ms > min_speech=128ms) without silence -> triggers SPEECH_START!
        for pkt_8k in _make_synthetic_8k_utterance(voiced_ms=200, silence_ms=20)[:8]:
            session.ingest_8k_frame_sync(pkt_8k)
        assert session.turn_epoch > pre_epoch, "Barge-in failed to increment turn_epoch!"
        assert transport.queued_frame_count == 0, "Barge-in failed to flush RTP playout queue!"
        print(
            f"  -> [BARGE-IN VERIFIED] epoch {pre_epoch} -> {session.turn_epoch}, "
            f"queued_rtp_frames={transport.queued_frame_count} (flushed={transport.flush_count})"
        )
        transport.stop()

    print("\n" + "=" * 76)
    print(
        f"  DRY-RUN PASSED: {total_turns_logged} turns logged with nanosecond stamps to "
        f"`{config.latency_log_path}`"
    )
    print("=" * 76)
    return 0


def run_live_server(config: PipelineConfig, transport_kind: str) -> int:
    """Starts live full-duplex SIP/RTP or Asterisk AudioSocket server on dedicated low-jitter threads."""
    import queue as _queue
    import threading as _threading

    ctx = AttendanceCallContext(language_hint=config.default_language)
    active_session: Optional[OmniCallV2Session] = None
    transport_ref: List[object] = []
    frame_q: _queue.Queue[Optional[Tuple[np.ndarray, int]]] = _queue.Queue(maxsize=512)

    def _pipeline_worker() -> None:
        while True:
            item = frame_q.get()
            if item is None:
                break
            frame_8k, t_rx_ns = item
            if active_session is not None:
                active_session.ingest_8k_frame_sync(frame_8k, t_rx_ns=t_rx_ns)

    worker = _threading.Thread(target=_pipeline_worker, daemon=True, name="omnicall-v2-worker")
    worker.start()

    def on_call_start(call_id: str) -> None:
        nonlocal active_session
        tr = transport_ref[0]  # type: ignore[assignment]
        active_session = OmniCallV2Session(
            config=config,
            call_context=ctx,
            transport=tr,  # type: ignore[arg-type]
            call_id=call_id,
        )
        print(f"\n[OmniCall v2] Call connected: {call_id} (lang={config.default_language})")
        _threading.Thread(
            target=active_session.play_opening_greeting_sync, daemon=True
        ).start()

    def on_call_end(call_id: str) -> None:
        print(f"\n[OmniCall v2] Call ended: {call_id}")

    def on_frame(frame_8k: np.ndarray, _sr: int, t_rx_ns: int) -> None:
        try:
            frame_q.put_nowait((frame_8k, t_rx_ns))
        except _queue.Full:
            pass

    if transport_kind == "audiosocket":
        transport = AsteriskAudioSocketTransport(
            on_inbound_8k_frame=on_frame,
            on_call_start=on_call_start,
            on_call_end=on_call_end,
            host=config.audiosocket_host,
            port=config.audiosocket_port,
        )
        endpoint_desc = f"Asterisk AudioSocket tcp://{config.audiosocket_host}:{config.audiosocket_port}"
    else:
        transport = SIPRTPTransport(
            on_inbound_8k_frame=on_frame,
            on_call_start=on_call_start,
            on_call_end=on_call_end,
            host=config.sip_host,
            sip_port=config.sip_port,
            rtp_port=config.rtp_port,
        )
        endpoint_desc = (
            f"SIP udp://{config.sip_host}:{config.sip_port} | "
            f"RTP PCMU udp://{config.sip_host}:{config.rtp_port}"
        )

    transport_ref.append(transport)
    transport.start()
    print(f"[OmniCall v2] Listening on {endpoint_desc} | English Accent={config.english_voice_accent}")

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[OmniCall v2] Shutting down...")
    finally:
        frame_q.put(None)
        transport.stop()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="OmniCall v2 — Sub-1000ms Local-First Multilingual Telecalling Pipeline"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic zero-GPU mock verification across te/hi/en and log JSONL telemetry",
    )
    parser.add_argument(
        "--transport",
        choices=["sip", "audiosocket"],
        default="sip",
        help="Live telephony transport adapter (default: sip for MicroSIP)",
    )
    parser.add_argument(
        "--lang",
        choices=["te", "hi", "en"],
        default=None,
        help="Override default call language (te, hi, en)",
    )
    parser.add_argument(
        "--english-accent",
        choices=["neutral", "indian"],
        default=None,
        help="Override ENGLISH_VOICE_ACCENT (default: neutral)",
    )
    parser.add_argument(
        "--vad-silence-ms",
        type=int,
        default=None,
        help="Override Silero VAD min_silence_duration_ms [160..300]",
    )
    parser.add_argument(
        "--convert-stt-fp16",
        action="store_true",
        help="Convert cached FP32 IndicConformer ONNX weights to FP16 on target GPU machine",
    )
    args = parser.parse_args(argv)

    cfg = PipelineConfig()
    if args.lang is not None:
        cfg.default_language = args.lang  # type: ignore[assignment]
    if args.english_accent is not None:
        cfg.english_voice_accent = args.english_accent  # type: ignore[assignment]
    if args.vad_silence_ms is not None:
        cfg.vad_min_silence_ms = args.vad_silence_ms
    cfg.__post_init__()

    if args.convert_stt_fp16:
        snap = resolve_cached_hf_snapshot(cfg.models_cache_dir, cfg.indic_conformer_repo)
        if snap is None:
            print(f"[Error] Cached {cfg.indic_conformer_repo} not found in {cfg.models_cache_dir}")
            return 1
        enc_fp16, ctc_fp16 = convert_indic_conformer_to_fp16(snap)
        print(f"[OK] Saved FP16 ONNX models:\n  - {enc_fp16}\n  - {ctc_fp16}")
        return 0

    if args.dry_run:
        return run_dry_run_suite(cfg)

    return run_live_server(cfg, transport_kind=args.transport)


if __name__ == "__main__":
    raise SystemExit(main())
