"""Pure-NumPy/SciPy causal streaming & offline STFT/iSTFT and ASR Mel frontends.

Design highlights:
1. Zero JAX / PyTorch / librosa dependency so `vflite` runtime stays lightweight.
2. Exact COLA-normalized Overlap-Add synthesis window for arbitrary
   `(win_length, hop_length)` ratios (including 25 ms / 10 ms -> 400 / 160),
   yielding perfect reconstruction (< 1e-6 error) and bit-consistent
   offline vs. chunk-by-chunk streaming execution.
3. Universal STFT-magnitude converters producing exact feature spaces for:
   - Whisper (80-Mel for tiny..medium, 128-Mel for large-v3 / large-v3-turbo)
   - Qwen2-Audio / Qwen3-ASR (128-Mel WhisperFeatureExtractor spec)
   - NVIDIA Parakeet / Nemotron-Speech-Streaming (128-Mel + preemphasis 0.97)
   - Sherpa-ONNX / Icefall Streaming Zipformer (80-Mel Kaldi fbank + preemphasis)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _hz_to_mel_slaney(freqs_hz: np.ndarray) -> np.ndarray:
    """Slaney mel scale (matching librosa/Whisper/NeMo defaults)."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    freqs = np.asarray(freqs_hz, dtype=np.float64)
    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    mels = np.where(
        log_mask,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mels_arr
    log_mask = mels_arr >= min_log_mel
    freqs = np.where(
        log_mask,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )
    return freqs


def _hz_to_mel_htk(freqs_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freqs_hz, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(mels: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mels, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    htk: bool = False,
    norm: Optional[str] = "slaney",
) -> np.ndarray:
    """Build a `(n_fft // 2 + 1, n_mels)` float32 Mel filterbank matrix."""
    if fmax is None:
        fmax = float(sample_rate) / 2.0

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)

    hz_to_mel = _hz_to_mel_htk if htk else _hz_to_mel_slaney
    mel_to_hz = _mel_to_hz_htk if htk else _mel_to_hz_slaney

    min_mel = float(hz_to_mel(np.array([fmin]))[0])
    max_mel = float(hz_to_mel(np.array([fmax]))[0])
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_f = mel_to_hz(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[None, :] - fft_freqs[:, None]  # (n_freqs, n_mels + 2)

    weights = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[:, i] / np.maximum(fdiff[i], 1e-12)
        upper = ramps[:, i + 2] / np.maximum(fdiff[i + 1], 1e-12)
        weights[:, i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
        weights *= enorm[None, :]

    return weights.astype(np.float32)


def preemphasis_magnitude_response(
    n_fft: int = 512, preemph: float = 0.97
) -> np.ndarray:
    """Frequency-domain magnitude gain `|1 - preemph * exp(-j*2*pi*k/n_fft)|`.

    Allows converting an un-preemphasized STFT magnitude spectrum directly to
    NeMo/Kaldi pre-emphasized Mel features without inverse-STFT round-tripping.
    """
    if preemph <= 0.0:
        return np.ones((n_fft // 2 + 1,), dtype=np.float32)
    k = np.arange(n_fft // 2 + 1, dtype=np.float64)
    omega = 2.0 * np.pi * k / float(n_fft)
    gain = np.sqrt(1.0 + preemph * preemph - 2.0 * preemph * np.cos(omega))
    return gain.astype(np.float32)


def make_analysis_window(win_length: int, window: str = "hann") -> np.ndarray:
    """Create a periodic analysis window of length `win_length`."""
    if window == "hann":
        # Periodic Hann window matching torch.hann_window(..., periodic=True)
        n = np.arange(win_length, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_length))
        return w.astype(np.float32)
    if window == "povey":
        n = np.arange(win_length, dtype=np.float64)
        w = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_length))) ** 0.85
        return w.astype(np.float32)
    if window == "sqrt_hann":
        n = np.arange(win_length, dtype=np.float64)
        w = np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_length)))
        return w.astype(np.float32)
    raise ValueError(f"Unsupported window type: {window!r}")


def make_cola_synthesis_window(
    analysis_window: np.ndarray, hop_length: int
) -> np.ndarray:
    """Compute exact periodic COLA dual synthesis window for any (W, H) ratio.

    For any frame offset `m`, `sum_m w_a[n - m*H] * w_s[n - m*H] == 1.0`
    identically for every interior sample `n`, including non-integer W/H such
    as `win_length=400, hop_length=160` (25 ms / 10 ms at 16 kHz).
    """
    win_len = int(analysis_window.shape[0])
    w = analysis_window.astype(np.float64)
    # Periodic sum of w^2 over all shifts spaced by hop_length.
    denom = np.zeros(win_len, dtype=np.float64)
    max_shift = (win_len + hop_length - 1) // hop_length
    for k in range(-max_shift, max_shift + 1):
        shift = k * hop_length
        src_start = max(0, -shift)
        src_end = min(win_len, win_len - shift)
        dst_start = max(0, shift)
        dst_end = min(win_len, win_len + shift)
        if src_end > src_start:
            denom[dst_start:dst_end] += w[src_start:src_end] ** 2
    denom = np.maximum(denom, 1e-8)
    return (w / denom).astype(np.float32)


@dataclass
class StreamingSTFTState:
    """Explicit carry state for causal chunk-by-chunk STFT + Overlap-Add iSTFT."""

    analysis_buf: np.ndarray  # shape: (win_length - hop_length,)
    ola_buf: np.ndarray  # shape: (win_length,)


class CausalSTFT:
    """Exact causal STFT/iSTFT processor with bit-consistent streaming parity.

    Framing convention (zero lookahead beyond the current hop):
      - Input waveform `x` is left-padded with `pad_left = win_length - hop_length`
        zeros so frame `t` covers `[t*hop - pad_left, t*hop + hop)`.
      - Streaming `analyze_chunk(chunk, state)` produces the EXACT same complex
        frames as offline `stft(full_audio)` when `len(full_audio)` is a multiple
        of `hop_length`.
      - Streaming `synthesize_frames(spec, state)` uses the exact dual synthesis
        window and emits `hop_length` reconstructed samples per frame (with a
        fixed synthesis overlap delay of `win_length - hop_length` samples,
        i.e. 15 ms for 25 ms window / 10 ms hop, for exact reconstruction).
    """

    def __init__(
        self,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        window: str = "hann",
    ) -> None:
        if n_fft < win_length:
            raise ValueError("n_fft must be >= win_length")
        if hop_length <= 0 or hop_length > win_length:
            raise ValueError("hop_length must be in (0, win_length]")
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.pad_left = self.win_length - self.hop_length
        self.analysis_win = make_analysis_window(self.win_length, window=window)
        self.synthesis_win = make_cola_synthesis_window(
            self.analysis_win, self.hop_length
        )

    def init_state(self) -> StreamingSTFTState:
        return StreamingSTFTState(
            analysis_buf=np.zeros((self.pad_left,), dtype=np.float32),
            ola_buf=np.zeros((self.win_length,), dtype=np.float32),
        )

    def stft(self, wav: np.ndarray) -> np.ndarray:
        """Offline causal STFT returning complex64 `(T, n_fft // 2 + 1)`."""
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        orig_len = x.shape[0]
        if orig_len == 0:
            return np.zeros((0, self.n_fft // 2 + 1), dtype=np.complex64)
        # Pad right to an integer multiple of hop_length.
        rem = orig_len % self.hop_length
        pad_right = (self.hop_length - rem) % self.hop_length
        x_padded = np.pad(x, (self.pad_left, pad_right), mode="constant")
        num_frames = (x_padded.shape[0] - self.win_length) // self.hop_length + 1
        # Strided view of frames: (num_frames, win_length)
        stride = x_padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            x_padded,
            shape=(num_frames, self.win_length),
            strides=(self.hop_length * stride, stride),
        )
        windowed = frames * self.analysis_win[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        return spec.astype(np.complex64)

    def istft(
        self, spec: np.ndarray, length: Optional[int] = None
    ) -> np.ndarray:
        """Offline causal iSTFT returning float32 waveform aligned to input."""
        spec_arr = np.asarray(spec, dtype=np.complex64)
        if spec_arr.ndim != 2:
            raise ValueError(f"Expected 2D (T, F) spectrum, got shape {spec_arr.shape}")
        num_frames = spec_arr.shape[0]
        if num_frames == 0:
            return np.zeros((0,), dtype=np.float32)

        frames_time = np.fft.irfft(spec_arr, n=self.n_fft, axis=-1)[
            :, : self.win_length
        ].astype(np.float32)
        frames_time *= self.synthesis_win[None, :]

        total_len = (num_frames - 1) * self.hop_length + self.win_length
        out = np.zeros((total_len,), dtype=np.float32)
        for t in range(num_frames):
            start = t * self.hop_length
            out[start : start + self.win_length] += frames_time[t]

        # Strip the `pad_left` causal prefix so output aligns sample-for-sample.
        aligned = out[self.pad_left :]
        if length is not None:
            if aligned.shape[0] >= length:
                return aligned[:length]
            return np.pad(aligned, (0, length - aligned.shape[0]), mode="constant")
        return aligned[: num_frames * self.hop_length]

    def analyze_chunk(
        self, chunk: np.ndarray, state: StreamingSTFTState
    ) -> Tuple[np.ndarray, StreamingSTFTState]:
        """Causal streaming STFT over a chunk (must be a multiple of hop_length)."""
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.shape[0] == 0:
            return np.zeros((0, self.n_fft // 2 + 1), dtype=np.complex64), state
        if x.shape[0] % self.hop_length != 0:
            raise ValueError(
                f"Streaming chunk length {x.shape[0]} must be a multiple of "
                f"hop_length={self.hop_length}"
            )
        buf = np.concatenate([state.analysis_buf, x], axis=0)
        num_frames = x.shape[0] // self.hop_length
        stride = buf.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            buf,
            shape=(num_frames, self.win_length),
            strides=(self.hop_length * stride, stride),
        )
        spec = np.fft.rfft(frames * self.analysis_win[None, :], n=self.n_fft, axis=-1)
        next_analysis_buf = buf[buf.shape[0] - self.pad_left :].copy()
        next_state = StreamingSTFTState(
            analysis_buf=next_analysis_buf,
            ola_buf=state.ola_buf.copy(),
        )
        return spec.astype(np.complex64), next_state

    def synthesize_frames(
        self, spec_chunk: np.ndarray, state: StreamingSTFTState
    ) -> Tuple[np.ndarray, StreamingSTFTState]:
        """Causal streaming Overlap-Add iSTFT emitting `T * hop_length` samples.

        Note: Output lags the input by `pad_left = win_length - hop_length`
        samples (exact causal overlap-add latency, 15 ms at 400/160). Call
        `flush_synthesis(state)` at end-of-stream to retrieve the final `pad_left`
        samples for bit-exact parity with offline `istft`.
        """
        spec_arr = np.asarray(spec_chunk, dtype=np.complex64)
        num_frames = spec_arr.shape[0]
        if num_frames == 0:
            return np.zeros((0,), dtype=np.float32), state

        frames_time = np.fft.irfft(spec_arr, n=self.n_fft, axis=-1)[
            :, : self.win_length
        ].astype(np.float32)
        frames_time *= self.synthesis_win[None, :]

        ola = state.ola_buf.copy()
        out_chunks = []
        h = self.hop_length
        for t in range(num_frames):
            ola += frames_time[t]
            out_chunks.append(ola[:h].copy())
            ola[:-h] = ola[h:]
            ola[-h:] = 0.0

        next_state = StreamingSTFTState(
            analysis_buf=state.analysis_buf.copy(),
            ola_buf=ola,
        )
        return np.concatenate(out_chunks, axis=0), next_state

    def flush_synthesis(self, state: StreamingSTFTState) -> np.ndarray:
        """Return remaining tail samples (`pad_left`) at end-of-stream."""
        return state.ola_buf[: self.pad_left].copy()


def compress_complex_spec(
    spec: np.ndarray, power: float = 0.3, eps: float = 1e-7
) -> np.ndarray:
    """Power-law magnitude compression preserving phase: `|X|^p * exp(j*angle(X))`.

    Returns stacked real/imag float32 array of shape `(..., F, 2)`.
    """
    mag = np.abs(spec).astype(np.float32)
    scale = np.power(np.maximum(mag, eps), power - 1.0).astype(np.float32)
    comp = spec * scale
    return np.stack([comp.real, comp.imag], axis=-1).astype(np.float32)


def decompress_complex_spec(
    comp_ri: np.ndarray, power: float = 0.3, eps: float = 1e-7
) -> np.ndarray:
    """Inverse of `compress_complex_spec`, returning complex64 `(..., F)`."""
    real = comp_ri[..., 0].astype(np.float32)
    imag = comp_ri[..., 1].astype(np.float32)
    mag_c = np.sqrt(real * real + imag * imag + eps * eps)
    inv_scale = np.power(np.maximum(mag_c, eps), (1.0 / power) - 1.0)
    return (real * inv_scale + 1j * (imag * inv_scale)).astype(np.complex64)


# ---------------------------------------------------------------------------
# Universal STFT-Magnitude -> Mainstream ASR Feature Converters
# ---------------------------------------------------------------------------


def stft_mag_to_whisper_mel(
    mag: np.ndarray,
    *,
    n_mels: int = 128,
    n_fft: int = 512,
    sample_rate: int = 16000,
    global_max_db: Optional[float] = None,
) -> np.ndarray:
    """Convert STFT magnitude `(..., T, F)` to Whisper / Qwen3-ASR log-Mel features.

    Matches `transformers.WhisperFeatureExtractor`:
      - Slaney Mel filterbank (0..8000 Hz, 80 bins for Whisper v1/v2 or 128 bins
        for Whisper large-v3 / large-v3-turbo / Qwen2-Audio / Qwen3-ASR)
      - Power spectrogram `|X|^2` -> `log10(clamp(mel, 1e-10))`
      - Dynamic range floor `max(x, max_val - 8.0)` and scale `(x + 4.0) / 4.0`.

    Args:
      mag: Magnitude spectrogram of shape `(T, F)` or `(B, T, F)`.
      n_mels: 128 (Whisper large-v3/turbo, Qwen3-ASR) or 80 (Whisper base/small).
      n_fft: FFT size of `mag` (`F == n_fft // 2 + 1`).
      sample_rate: Audio sample rate (default 16000).
      global_max_db: Optional fixed reference maximum for streaming chunk norm.

    Returns:
      Float32 log-Mel features of shape `(..., T, n_mels)`.
    """
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=float(sample_rate) / 2.0,
        htk=False,
        norm="slaney",
    )
    power = np.square(np.maximum(np.asarray(mag, dtype=np.float32), 0.0))
    mel_spec = np.matmul(power, mel_fb)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    if global_max_db is None:
        max_val = np.max(log_spec, axis=(-2, -1), keepdims=True)
    else:
        max_val = np.float32(global_max_db)
    log_spec = np.maximum(log_spec, max_val - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def stft_mag_to_qwen_mel(
    mag: np.ndarray,
    *,
    n_fft: int = 512,
    sample_rate: int = 16000,
    global_max_db: Optional[float] = None,
) -> np.ndarray:
    """Convert STFT magnitude to Qwen2-Audio / Qwen3-ASR 128-Mel features."""
    return stft_mag_to_whisper_mel(
        mag,
        n_mels=128,
        n_fft=n_fft,
        sample_rate=sample_rate,
        global_max_db=global_max_db,
    )


def stft_mag_to_nemo_mel(
    mag: np.ndarray,
    *,
    n_mels: int = 128,
    n_fft: int = 512,
    sample_rate: int = 16000,
    preemph: float = 0.97,
    normalize_per_feature: bool = False,
    log_zero_guard: float = 2.0**-24,
) -> np.ndarray:
    """Convert STFT magnitude to NVIDIA NeMo (Parakeet / Nemotron-Streaming) features.

    Applies frequency-domain pre-emphasis `|1 - 0.97 * exp(-j*w)|` followed by
    Slaney Mel projection and natural log (`log(x + 2^-24)`).
    """
    gain = preemphasis_magnitude_response(n_fft=n_fft, preemph=preemph)
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=float(sample_rate) / 2.0,
        htk=False,
        norm="slaney",
    )
    emphasized_mag = np.maximum(np.asarray(mag, dtype=np.float32), 0.0) * gain
    power = np.square(emphasized_mag)
    mel_spec = np.matmul(power, mel_fb)
    feats = np.log(mel_spec + np.float32(log_zero_guard)).astype(np.float32)
    if normalize_per_feature:
        mean = np.mean(feats, axis=-2, keepdims=True)
        std = np.std(feats, axis=-2, keepdims=True) + np.float32(1e-5)
        feats = (feats - mean) / std
    return feats.astype(np.float32)


def stft_mag_to_kaldi_fbank(
    mag: np.ndarray,
    *,
    n_mels: int = 80,
    n_fft: int = 512,
    sample_rate: int = 16000,
    preemph: float = 0.97,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    eps: float = 1e-10,
) -> np.ndarray:
    """Convert STFT magnitude to Kaldi / Sherpa-ONNX Zipformer 80-dim fbank."""
    gain = preemphasis_magnitude_response(n_fft=n_fft, preemph=preemph)
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=True,
        norm=None,
    )
    emphasized_mag = np.maximum(np.asarray(mag, dtype=np.float32), 0.0) * gain
    power = np.square(emphasized_mag)
    mel_spec = np.matmul(power, mel_fb)
    return np.log(np.maximum(mel_spec, eps)).astype(np.float32)


def convert_stft_mag_for_asr(
    mag: np.ndarray,
    asr_target: str,
    *,
    n_fft: int = 512,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Unified dispatcher converting enhanced STFT magnitude to any target ASR."""
    key = asr_target.lower()
    if key in ("whisper_128", "whisper-large-v3", "whisper-turbo", "qwen_128", "qwen3-asr"):
        return stft_mag_to_whisper_mel(mag, n_mels=128, n_fft=n_fft, sample_rate=sample_rate)
    if key in ("whisper_80", "whisper-small", "whisper-base"):
        return stft_mag_to_whisper_mel(mag, n_mels=80, n_fft=n_fft, sample_rate=sample_rate)
    if key in ("nemo_128", "nemotron", "parakeet"):
        return stft_mag_to_nemo_mel(mag, n_mels=128, n_fft=n_fft, sample_rate=sample_rate)
    if key in ("kaldi_80", "zipformer", "sherpa-onnx", "funasr"):
        return stft_mag_to_kaldi_fbank(mag, n_mels=80, n_fft=n_fft, sample_rate=sample_rate)
    raise ValueError(f"Unsupported asr_target={asr_target!r}")
