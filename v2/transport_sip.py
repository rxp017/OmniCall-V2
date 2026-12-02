"""
Pluggable Full-Duplex Telephony Transports (`v2/transport_sip.py`).

Supports (per user selection):
1. `SIPRTPTransport` (Default): Raw SIP/RTP server (RFC 3261 UAS + RFC 3550
   G.711 u-law 8 kHz 20 ms RTP frames for MicroSIP). Upgrades v1 `sip_server.py`
   from half-duplex blocking `time.sleep` to full-duplex with instant atomic
   playout queue flushing on caller barge-in!
2. `AsteriskAudioSocketTransport`: Asterisk AudioSocket TCP server (`0x01` UUID,
   `0x10` 8 kHz 16-bit signed linear PCM 20 ms 320-byte frames, `0x00` hangup)
   with atomic playout queue flush on barge-in.
3. `DryRunMemoryTransport`: In-memory deterministic transport for `--dry-run`
   and automated unit tests (zero network sockets required).
"""

from __future__ import annotations

import abc
import queue
import re
import socket
import struct
import threading
import time
import uuid
from typing import Callable, List, Optional, Tuple

import numpy as np

from .audio import (
    float32_to_pcm16_bytes,
    float32_to_ulaw,
    pcm16_bytes_to_float32,
    resample_audio,
    slice_rtp_ulaw_frames,
    ulaw_to_float32,
)

InboundFrameCallback = Callable[[np.ndarray, int, int], None]
CallLifecycleCallback = Callable[[str], None]


class AudioTransport(abc.ABC):
    """Abstract full-duplex telephony audio adapter."""

    @abc.abstractmethod
    def start(self) -> None: ...

    @abc.abstractmethod
    def stop(self) -> None: ...

    @abc.abstractmethod
    def enqueue_outbound_audio(
        self, audio_f32: np.ndarray, sample_rate: int, turn_epoch: int
    ) -> int:
        """
        Resamples to transport native rate (8 kHz), slices into 20 ms frames,
        queues for paced transmission, and returns the number of frames queued.
        """

    @abc.abstractmethod
    def flush_playout(self) -> int:
        """Immediately drops all queued outbound audio frames (barge-in flush)."""


class DryRunMemoryTransport(AudioTransport):
    """Deterministic in-memory loopback transport for `--dry-run` and unit tests."""

    def __init__(self) -> None:
        self._outbound_ulaw_packets: queue.Queue[Tuple[int, bytes]] = queue.Queue()
        self.sent_packets_history: List[Tuple[int, bytes]] = []
        self.flush_count: int = 0
        self.running: bool = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def enqueue_outbound_audio(
        self, audio_f32: np.ndarray, sample_rate: int, turn_epoch: int
    ) -> int:
        audio_8k = resample_audio(audio_f32, sample_rate, 8000)
        ulaw = float32_to_ulaw(audio_8k)
        frames = slice_rtp_ulaw_frames(ulaw, frame_bytes=160)
        for pkt in frames:
            self._outbound_ulaw_packets.put((turn_epoch, pkt))
            self.sent_packets_history.append((turn_epoch, pkt))
        return len(frames)

    def flush_playout(self) -> int:
        dropped = 0
        while True:
            try:
                self._outbound_ulaw_packets.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        self.flush_count += 1
        return dropped

    @property
    def queued_frame_count(self) -> int:
        return self._outbound_ulaw_packets.qsize()


class SIPRTPTransport(AudioTransport):
    """
    Full-duplex MicroSIP / RFC 3261 SIP + RFC 3550 PCMU (8 kHz u-law) RTP server.
    Reuses SIP signaling & RTP framing conventions from `omnicall/sip_server.py`
    while enabling continuous inbound listening + instant barge-in playout flush.
    """

    SSRC = 0x1234ABCD

    def __init__(
        self,
        on_inbound_8k_frame: InboundFrameCallback,
        on_call_start: Optional[CallLifecycleCallback] = None,
        on_call_end: Optional[CallLifecycleCallback] = None,
        host: str = "127.0.0.1",
        sip_port: int = 5080,
        rtp_port: int = 10000,
    ) -> None:
        self.host = host
        self.sip_port = sip_port
        self.rtp_port = rtp_port
        self._on_frame = on_inbound_8k_frame
        self._on_call_start = on_call_start
        self._on_call_end = on_call_end

        self.running = False
        self.active_call = False
        self.call_id: str = ""
        self.client_rtp_addr: Optional[Tuple[str, int]] = None
        self.server_tag = "omnicall_v2_tag"

        self._rtp_seq = 100
        self._rtp_ts = 1600
        self._playout_q: queue.Queue[Tuple[int, bytes]] = queue.Queue()
        self._valid_min_epoch: int = 0
        self._lock = threading.Lock()

        self._sip_sock: Optional[socket.socket] = None
        self._rtp_sock: Optional[socket.socket] = None

    @staticmethod
    def parse_sip_headers(data: str) -> dict:
        lines = data.split("\r\n")
        headers = {"request_line": lines[0] if lines else ""}
        for line in lines[1:]:
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            headers[key.strip().lower()] = val.strip()
        return headers

    def start(self) -> None:
        self.running = True
        self._sip_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sip_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sip_sock.bind((self.host, self.sip_port))
        self._sip_sock.settimeout(0.5)

        self._rtp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rtp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._rtp_sock.bind((self.host, self.rtp_port))
        self._rtp_sock.settimeout(0.2)

        threading.Thread(target=self._sip_loop, daemon=True, name="omnicall-v2-sip").start()
        threading.Thread(target=self._rtp_rx_loop, daemon=True, name="omnicall-v2-rtp-rx").start()
        threading.Thread(target=self._rtp_tx_loop, daemon=True, name="omnicall-v2-rtp-tx").start()

    def stop(self) -> None:
        self.running = False
        self.active_call = False
        self.flush_playout()
        for sock in (self._sip_sock, self._rtp_sock):
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def enqueue_outbound_audio(
        self, audio_f32: np.ndarray, sample_rate: int, turn_epoch: int
    ) -> int:
        if not self.active_call or audio_f32.size == 0:
            return 0
        audio_8k = resample_audio(audio_f32, sample_rate, 8000)
        ulaw = float32_to_ulaw(audio_8k)
        frames = slice_rtp_ulaw_frames(ulaw, frame_bytes=160)
        for frame in frames:
            self._playout_q.put((turn_epoch, frame))
        return len(frames)

    def flush_playout(self) -> int:
        dropped = 0
        while True:
            try:
                self._playout_q.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        return dropped

    def invalidate_epochs_below(self, min_epoch: int) -> None:
        with self._lock:
            self._valid_min_epoch = max(self._valid_min_epoch, min_epoch)
        self.flush_playout()

    def _sip_loop(self) -> None:
        assert self._sip_sock is not None
        while self.running:
            try:
                data_bytes, addr = self._sip_sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            data = data_bytes.decode("utf-8", errors="ignore")
            headers = self.parse_sip_headers(data)
            req = headers.get("request_line", "")
            if req.startswith("REGISTER"):
                self._handle_register(headers, addr)
            elif req.startswith("INVITE"):
                self._handle_invite(data, headers, addr)
            elif req.startswith("BYE") or req.startswith("CANCEL"):
                self._handle_bye(headers, addr)
            elif req.startswith("OPTIONS"):
                resp = (
                    "SIP/2.0 200 OK\r\n"
                    f"Via: {headers.get('via', '')}\r\n"
                    f"From: {headers.get('from', '')}\r\n"
                    f"To: {headers.get('to', '')}\r\n"
                    f"Call-ID: {headers.get('call-id', '')}\r\n"
                    f"CSeq: {headers.get('cseq', '')}\r\n"
                    "Allow: INVITE, ACK, CANCEL, BYE, OPTIONS\r\n"
                    "Content-Length: 0\r\n\r\n"
                )
                self._sip_sock.sendto(resp.encode("utf-8"), addr)

    def _handle_register(self, headers: dict, addr: Tuple[str, int]) -> None:
        assert self._sip_sock is not None
        contact = headers.get("contact", f"<sip:100@{self.host}:{self.sip_port}>")
        resp = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {headers.get('via', '')}\r\n"
            f"From: {headers.get('from', '')}\r\n"
            f"To: {headers.get('to', '')};tag=omnicall_reg\r\n"
            f"Call-ID: {headers.get('call-id', '')}\r\n"
            f"CSeq: {headers.get('cseq', '')}\r\n"
            f"Contact: {contact};expires=3600\r\n"
            "Expires: 3600\r\n"
            "Content-Length: 0\r\n\r\n"
        )
        self._sip_sock.sendto(resp.encode("utf-8"), addr)

    def _handle_invite(self, data: str, headers: dict, addr: Tuple[str, int]) -> None:
        assert self._sip_sock is not None
        m_port = re.search(r"m=audio\s+(\d+)\s+RTP", data)
        client_rtp_port = int(m_port.group(1)) if m_port else 4000
        self.client_rtp_addr = (addr[0], client_rtp_port)
        self.call_id = headers.get("call-id", str(uuid.uuid4()))
        self.flush_playout()
        self.active_call = True

        via = headers.get("via", "")
        from_h = headers.get("from", "")
        to_h = headers.get("to", "")
        cseq = headers.get("cseq", "")

        for status_line, tag_suffix in (
            ("SIP/2.0 100 Trying", ""),
            ("SIP/2.0 180 Ringing", f";tag={self.server_tag}"),
        ):
            pkt = (
                f"{status_line}\r\nVia: {via}\r\nFrom: {from_h}\r\nTo: {to_h}{tag_suffix}\r\n"
                f"Call-ID: {self.call_id}\r\nCSeq: {cseq}\r\nContent-Length: 0\r\n\r\n"
            )
            self._sip_sock.sendto(pkt.encode("utf-8"), addr)

        sdp = (
            "v=0\r\n"
            f"o=OmniCallV2 1000 1000 IN IP4 {self.host}\r\n"
            "s=OmniCall v2 Full-Duplex Session\r\n"
            f"c=IN IP4 {self.host}\r\n"
            "t=0 0\r\n"
            f"m=audio {self.rtp_port} RTP/AVP 0\r\n"
            "a=rtpmap:0 PCMU/8000\r\n"
            "a=ptime:20\r\n"
            "a=sendrecv\r\n"
        )
        sdp_bytes = sdp.encode("utf-8")
        resp_ok = (
            f"SIP/2.0 200 OK\r\nVia: {via}\r\nFrom: {from_h}\r\nTo: {to_h};tag={self.server_tag}\r\n"
            f"Call-ID: {self.call_id}\r\nCSeq: {cseq}\r\n"
            f"Contact: <sip:omnicall@{self.host}:{self.sip_port}>\r\n"
            f"Content-Type: application/sdp\r\nContent-Length: {len(sdp_bytes)}\r\n\r\n{sdp}"
        )
        self._sip_sock.sendto(resp_ok.encode("utf-8"), addr)
        if self._on_call_start is not None:
            self._on_call_start(self.call_id)

    def _handle_bye(self, headers: dict, addr: Tuple[str, int]) -> None:
        assert self._sip_sock is not None
        ended_id = self.call_id
        self.active_call = False
        self.client_rtp_addr = None
        self.flush_playout()
        resp = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {headers.get('via', '')}\r\n"
            f"From: {headers.get('from', '')}\r\n"
            f"To: {headers.get('to', '')}\r\n"
            f"Call-ID: {headers.get('call-id', '')}\r\n"
            f"CSeq: {headers.get('cseq', '')}\r\n"
            "Content-Length: 0\r\n\r\n"
        )
        self._sip_sock.sendto(resp.encode("utf-8"), addr)
        if self._on_call_end is not None and ended_id:
            self._on_call_end(ended_id)

    def _rtp_rx_loop(self) -> None:
        assert self._rtp_sock is not None
        while self.running:
            try:
                pkt, _ = self._rtp_sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            if not self.active_call or len(pkt) <= 12:
                continue
            t_rx_ns = time.perf_counter_ns()
            # RFC 3550: account for CSRC count (CC) and optional extension bit (X)
            cc = pkt[0] & 0x0F
            has_ext = (pkt[0] & 0x10) != 0
            hdr_len = 12 + 4 * cc
            if has_ext and len(pkt) >= hdr_len + 4:
                ext_words = struct.unpack("!H", pkt[hdr_len + 2 : hdr_len + 4])[0]
                hdr_len += 4 + 4 * ext_words
            payload = pkt[hdr_len:]
            if not payload:
                continue
            audio_8k = ulaw_to_float32(payload)
            self._on_frame(audio_8k, 8000, t_rx_ns)

    def _rtp_tx_loop(self) -> None:
        assert self._rtp_sock is not None
        next_deadline = time.perf_counter()
        while self.running:
            try:
                epoch, chunk_160 = self._playout_q.get(timeout=0.05)
            except queue.Empty:
                next_deadline = time.perf_counter()
                continue

            if not self.active_call or self.client_rtp_addr is None:
                continue
            with self._lock:
                if epoch < self._valid_min_epoch:
                    continue

            header = struct.pack(
                "!BBHII",
                0x80,
                0x00,  # PCMU payload type 0
                self._rtp_seq & 0xFFFF,
                self._rtp_ts & 0xFFFFFFFF,
                self.SSRC,
            )
            try:
                self._rtp_sock.sendto(header + chunk_160, self.client_rtp_addr)
            except OSError:
                continue
            self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
            self._rtp_ts = (self._rtp_ts + 160) & 0xFFFFFFFF

            next_deadline += 0.020
            sleep_for = next_deadline - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_deadline = time.perf_counter()


class AsteriskAudioSocketTransport(AudioTransport):
    """
    Full-duplex Asterisk `AudioSocket` TCP transport (`res_audiosocket`).

    Wire framing (big-endian 3-byte header `[kind:uint8, length:uint16]`):
    - `0x01`: 16-byte binary call UUID
    - `0x10`: 8 kHz 16-bit signed linear little-endian PCM (`slin`, 320 bytes = 20 ms)
    - `0x00`: Hangup
    - `0xFF`: Error
    """

    MSG_HANGUP = 0x00
    MSG_UUID = 0x01
    MSG_AUDIO_SLIN8K = 0x10
    FRAME_BYTES_SLIN8K = 320  # 160 int16 samples = 20 ms @ 8 kHz

    def __init__(
        self,
        on_inbound_8k_frame: InboundFrameCallback,
        on_call_start: Optional[CallLifecycleCallback] = None,
        on_call_end: Optional[CallLifecycleCallback] = None,
        host: str = "127.0.0.1",
        port: int = 9092,
    ) -> None:
        self.host = host
        self.port = port
        self._on_frame = on_inbound_8k_frame
        self._on_call_start = on_call_start
        self._on_call_end = on_call_end

        self.running = False
        self._server_sock: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._playout_q: queue.Queue[Tuple[int, bytes]] = queue.Queue()
        self._valid_min_epoch: int = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        self.running = True
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(2)
        self._server_sock.settimeout(0.5)
        threading.Thread(target=self._accept_loop, daemon=True, name="audiosocket-accept").start()
        threading.Thread(target=self._tx_loop, daemon=True, name="audiosocket-tx").start()

    def stop(self) -> None:
        self.running = False
        self.flush_playout()
        for s in (self._conn, self._server_sock):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass

    def enqueue_outbound_audio(
        self, audio_f32: np.ndarray, sample_rate: int, turn_epoch: int
    ) -> int:
        if self._conn is None or audio_f32.size == 0:
            return 0
        audio_8k = resample_audio(audio_f32, sample_rate, 8000)
        pcm_bytes = float32_to_pcm16_bytes(audio_8k)
        queued = 0
        for offset in range(0, len(pcm_bytes), self.FRAME_BYTES_SLIN8K):
            chunk = pcm_bytes[offset : offset + self.FRAME_BYTES_SLIN8K]
            if len(chunk) < self.FRAME_BYTES_SLIN8K:
                chunk = chunk + b"\x00" * (self.FRAME_BYTES_SLIN8K - len(chunk))
            self._playout_q.put((turn_epoch, chunk))
            queued += 1
        return queued

    def flush_playout(self) -> int:
        dropped = 0
        while True:
            try:
                self._playout_q.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        return dropped

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while self.running:
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conn = conn
            self.flush_playout()
            call_id = str(uuid.uuid4())
            try:
                while self.running:
                    hdr = self._recv_exact(conn, 3)
                    if hdr is None:
                        break
                    kind, length = struct.unpack("!BH", hdr)
                    payload = self._recv_exact(conn, length) if length > 0 else b""
                    if payload is None:
                        break
                    if kind == self.MSG_UUID and len(payload) == 16:
                        call_id = str(uuid.UUID(bytes=payload))
                        if self._on_call_start is not None:
                            self._on_call_start(call_id)
                    elif kind == self.MSG_AUDIO_SLIN8K and payload:
                        t_rx_ns = time.perf_counter_ns()
                        self._on_frame(pcm16_bytes_to_float32(payload), 8000, t_rx_ns)
                    elif kind == self.MSG_HANGUP:
                        break
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                self._conn = None
                if self._on_call_end is not None:
                    self._on_call_end(call_id)

    def _tx_loop(self) -> None:
        next_deadline = time.perf_counter()
        while self.running:
            try:
                epoch, slin_320 = self._playout_q.get(timeout=0.05)
            except queue.Empty:
                next_deadline = time.perf_counter()
                continue
            conn = self._conn
            if conn is None:
                continue
            with self._lock:
                if epoch < self._valid_min_epoch:
                    continue
            pkt = struct.pack("!BH", self.MSG_AUDIO_SLIN8K, len(slin_320)) + slin_320
            try:
                conn.sendall(pkt)
            except OSError:
                continue
            next_deadline += 0.020
            sleep_for = next_deadline - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_deadline = time.perf_counter()
