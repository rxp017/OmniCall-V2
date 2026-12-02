"""
Low-latency telephony codecs (ITU-T G.711 u-law) and streaming polyphase FIR
resamplers for OmniCall v2.

Python 3.13+ Compatibility:
`audioop` was removed from Python 3.13 stdlib. This module uses `audioop` or
`audioop_lts` when installed and automatically falls back to an exact ITU-T G.711
vectorized NumPy LUT implementation so SIP/RTP u-law framing never breaks.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

try:
    import audioop as _audioop  # type: ignore[import-not-found]
except ImportError:
    try:
        import audioop_lts as _audioop  # type: ignore[import-not-found]
    except ImportError:
        _audioop = None

try:
    import scipy.signal as _sps
except ImportError:
    _sps = None


# ---------------------------------------------------------------------------
# ITU-T G.711 u-law (PCMU) Lookup Tables (Pure NumPy Fallback)
# ---------------------------------------------------------------------------
def _build_ulaw_decode_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.int16)
    for i in range(256):
        u = (~i) & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = (((mantissa << 3) + 0x84) << exponent) - 0x84
        lut[i] = -sample if sign else sample
    return lut


_ULAW_DECODE_LUT: np.ndarray = _build_ulaw_decode_lut()
_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635


def ulaw_to_pcm16_bytes(ulaw_bytes: bytes) -> bytes:
    """Decodes 8-bit G.711 u-law bytes into 16-bit signed little-endian PCM bytes."""
    if not ulaw_bytes:
        return b""
    if _audioop is not None:
        return _audioop.ulaw2lin(ulaw_bytes, 2)
    idx = np.frombuffer(ulaw_bytes, dtype=np.uint8)
    return _ULAW_DECODE_LUT[idx].tobytes()


def pcm16_bytes_to_ulaw(pcm16_bytes: bytes) -> bytes:
    """Encodes 16-bit signed little-endian PCM bytes into 8-bit G.711 u-law bytes."""
    if not pcm16_bytes:
        return b""
    if _audioop is not None:
        return _audioop.lin2ulaw(pcm16_bytes, 2)
    samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0x00).astype(np.uint8)
    mag = np.minimum(np.abs(samples), _ULAW_CLIP) + _ULAW_BIAS
    # Exponent = floor(log2(mag)) - 7, clamped to [0, 7]
    exp = np.clip(np.floor(np.log2(np.maximum(mag, 1))).astype(np.int32) - 7, 0, 7)
    mantissa = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp.astype(np.uint8) << 4) | mantissa.astype(np.uint8))) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def ulaw_to_float32(ulaw_bytes: bytes) -> np.ndarray:
    """Decodes G.711 u-law bytes directly to normalized float32 [-1.0, 1.0]."""
    if not ulaw_bytes:
        return np.zeros((0,), dtype=np.float32)
    idx = np.frombuffer(ulaw_bytes, dtype=np.uint8)
    return _ULAW_DECODE_LUT[idx].astype(np.float32) / 32768.0


def float32_to_ulaw(audio: np.ndarray) -> bytes:
    """Encodes float32 [-1.0, 1.0] mono audio into G.711 u-law bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16).tobytes()
    return pcm16_bytes_to_ulaw(pcm16)


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Converts float32 [-1.0, 1.0] mono audio to 16-bit little-endian PCM bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def pcm16_bytes_to_float32(pcm16_bytes: bytes) -> np.ndarray:
    """Converts 16-bit little-endian PCM bytes to float32 [-1.0, 1.0]."""
    if not pcm16_bytes:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Polyphase FIR Resampling (Batch + Low-Latency Streaming 8 kHz -> 16 kHz)
# ---------------------------------------------------------------------------
def _design_lowpass_fir(num_taps: int, cutoff_norm: float, gain: float = 1.0) -> np.ndarray:
    """Windowed-sinc Kaiser/Hamming lowpass FIR filter without external deps."""
    m = num_taps - 1
    n = np.arange(num_taps, dtype=np.float64) - (m / 2.0)
    h = cutoff_norm * np.sinc(cutoff_norm * n)
    window = np.hamming(num_taps)
    h *= window
    s = np.sum(h)
    if s != 0.0:
        h = h * (gain / s)
    return h.astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    High-quality rational polyphase / anti-aliased windowed-sinc FIR resampler.
    Uses `scipy.signal.resample_poly` when installed, with a fast O(N_out * K)
    vectorized pure-NumPy anti-aliased FIR fallback (~1 ms/sec of audio).
    """
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)

    if _sps is not None:
        g = math.gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return _sps.resample_poly(audio.astype(np.float32, copy=False), up, down).astype(np.float32)

    # Fast vectorized pure-NumPy anti-aliased windowed-sinc FIR resampler
    x = audio.astype(np.float32, copy=False)
    n_in = x.size
    ratio = float(target_sr) / float(orig_sr)
    n_out = max(1, int(round(n_in * ratio)))
    fc = min(1.0, ratio)  # Anti-aliasing cutoff normalized to orig_sr Nyquist
    half_w = min(32, max(8, int(math.ceil(6.0 / fc))))

    x_pad = np.pad(x, (half_w, half_w + 1), mode="constant")
    pos = np.arange(n_out, dtype=np.float32)[:, None] / ratio
    i0 = np.floor(pos).astype(np.int32)
    offsets = np.arange(-half_w, half_w + 1, dtype=np.int32)[None, :]
    dt = (i0 + offsets).astype(np.float32) - pos

    # Hamming-windowed anti-aliasing sinc kernel
    win = 0.54 + 0.46 * np.cos(np.pi * np.clip(dt / float(half_w), -1.0, 1.0))
    weights = (fc * np.sinc(fc * dt) * win).astype(np.float32)
    row_sum = np.sum(weights, axis=1, keepdims=True)
    weights /= np.maximum(row_sum, 1e-8)

    idx = np.clip(i0 + offsets + half_w, 0, x_pad.size - 1)
    return np.sum(x_pad[idx] * weights, axis=1, dtype=np.float32)


class StreamingUpsampler8kTo16k:
    """
    Stateful low-latency 2x polyphase FIR upsampler (8 kHz -> 16 kHz) for 10-20 ms
    RTP/AudioSocket frames. Preserves filter delay line across packet boundaries
    so Silero VAD and Indic-Conformer see continuous, click-free waveforms.
    """

    def __init__(self, half_len_8k: int = 8) -> None:
        # 2x interpolation filter: 33 taps at 16 kHz (even taps = identity, odd taps = midpoint FIR)
        num_taps = 4 * half_len_8k + 1  # 33 taps -> ~1 ms group delay
        self._taps: np.ndarray = _design_lowpass_fir(num_taps=num_taps, cutoff_norm=0.5, gain=2.0)
        self._state_16k: np.ndarray = np.zeros(num_taps - 1, dtype=np.float32)

    def reset(self) -> None:
        self._state_16k.fill(0.0)

    def process(self, frame_8k: np.ndarray) -> np.ndarray:
        """Upsamples an 8 kHz float32 frame (e.g., 160 samples = 20 ms) into 16 kHz (320 samples)."""
        if frame_8k.size == 0:
            return np.zeros((0,), dtype=np.float32)
        up = np.zeros(frame_8k.size * 2, dtype=np.float32)
        up[::2] = frame_8k.astype(np.float32, copy=False)
        padded = np.concatenate((self._state_16k, up))
        # Valid cross-correlation / convolution keeping exact causal length `up.size`
        taps_rev = self._taps[::-1]
        # Strided vectorized FIR across `up.size` outputs (fast for 160-320 samples: <0.1 ms)
        shape = (up.size, self._taps.size)
        strides = (padded.strides[0], padded.strides[0])
        windows = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
        out = windows @ taps_rev
        self._state_16k = padded[up.size :]
        return out.astype(np.float32)


class FrameChunker16k:
    """
    Slices arbitrary 16 kHz resampled chunks (e.g., 320 samples per 20 ms RTP packet)
    into exact 512-sample (32 ms) frames required by Silero VAD v5.
    """

    SILERO_FRAME_SAMPLES = 512  # 32 ms @ 16,000 Hz

    def __init__(self) -> None:
        self._buf = np.zeros((0,), dtype=np.float32)

    def reset(self) -> None:
        self._buf = np.zeros((0,), dtype=np.float32)

    def push(self, samples_16k: np.ndarray) -> List[np.ndarray]:
        if samples_16k.size == 0:
            return []
        self._buf = np.concatenate((self._buf, samples_16k.astype(np.float32, copy=False)))
        frames: List[np.ndarray] = []
        while self._buf.size >= self.SILERO_FRAME_SAMPLES:
            frames.append(self._buf[: self.SILERO_FRAME_SAMPLES].copy())
            self._buf = self._buf[self.SILERO_FRAME_SAMPLES :]
        return frames

    def flush_padded(self) -> Optional[np.ndarray]:
        if self._buf.size == 0:
            return None
        pad = np.zeros(self.SILERO_FRAME_SAMPLES - self._buf.size, dtype=np.float32)
        frame = np.concatenate((self._buf, pad))
        self._buf = np.zeros((0,), dtype=np.float32)
        return frame


def slice_rtp_ulaw_frames(ulaw_bytes: bytes, frame_bytes: int = 160) -> List[bytes]:
    """Splits G.711 u-law stream into exact 20 ms (160-byte) RTP payloads, padding final tail with 0xFF silence."""
    if not ulaw_bytes:
        return []
    packets: List[bytes] = []
    for offset in range(0, len(ulaw_bytes), frame_bytes):
        chunk = ulaw_bytes[offset : offset + frame_bytes]
        if len(chunk) < frame_bytes:
            chunk = chunk + (b"\xff" * (frame_bytes - len(chunk)))
        packets.append(chunk)
    return packets
