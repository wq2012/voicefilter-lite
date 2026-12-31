"""Unit tests for causal streaming STFT/iSTFT and universal ASR feature bridges."""

from __future__ import annotations

import numpy as np
import pytest

from vflite.audio_frontend import (
    CausalSTFT,
    compress_complex_spec,
    convert_stft_mag_for_asr,
    decompress_complex_spec,
    stft_mag_to_kaldi_fbank,
    stft_mag_to_nemo_mel,
    stft_mag_to_whisper_mel,
)


@pytest.mark.parametrize(
    "n_fft,win_len,hop_len",
    [(512, 400, 160), (400, 400, 160), (512, 320, 160)],
)
def test_offline_stft_istft_perfect_reconstruction(n_fft, win_len, hop_len):
    rng = np.random.default_rng(123)
    wav = rng.normal(0.0, 0.2, size=(16000,)).astype(np.float32)
    stft = CausalSTFT(n_fft=n_fft, win_length=win_len, hop_length=hop_len, window="hann")
    spec = stft.stft(wav)
    recon = stft.istft(spec, length=wav.shape[0])
    # Interior samples away from the final boundary must reconstruct to < 1e-5.
    margin = win_len
    err = float(np.max(np.abs(wav[:-margin] - recon[:-margin])))
    assert err < 1e-5, f"Reconstruction error too large: {err}"


@pytest.mark.parametrize("chunk_hops", [[1] * 25, [3, 7, 5, 10], [4, 4, 8, 9]])
def test_streaming_stft_istft_matches_offline_exactly(chunk_hops):
    hop = 160
    total_hops = sum(chunk_hops)
    rng = np.random.default_rng(7)
    wav = rng.normal(0.0, 0.2, size=(total_hops * hop,)).astype(np.float32)

    stft = CausalSTFT(n_fft=512, win_length=400, hop_length=hop, window="hann")
    offline_spec = stft.stft(wav)
    offline_wav = stft.istft(offline_spec, length=wav.shape[0])

    state = stft.init_state()
    stream_specs = []
    stream_wavs = []
    cursor = 0
    for h_cnt in chunk_hops:
        chunk = wav[cursor : cursor + h_cnt * hop]
        cursor += h_cnt * hop
        sp, state = stft.analyze_chunk(chunk, state)
        wv, state = stft.synthesize_frames(sp, state)
        stream_specs.append(sp)
        stream_wavs.append(wv)

    tail = stft.flush_synthesis(state)
    full_stream_spec = np.concatenate(stream_specs, axis=0)
    full_stream_wav = np.concatenate(stream_wavs + [tail], axis=0)[stft.pad_left :]
    full_stream_wav = full_stream_wav[: wav.shape[0]]

    spec_err = float(np.max(np.abs(offline_spec - full_stream_spec)))
    wav_err = float(np.max(np.abs(offline_wav - full_stream_wav)))
    assert spec_err < 1e-5, f"STFT streaming mismatch: {spec_err}"
    assert wav_err < 1e-5, f"iSTFT streaming mismatch: {wav_err}"


def test_complex_compression_roundtrip():
    rng = np.random.default_rng(99)
    spec = (rng.normal(0, 1, (30, 257)) + 1j * rng.normal(0, 1, (30, 257))).astype(np.complex64)
    comp = compress_complex_spec(spec, power=0.3)
    assert comp.shape == (30, 257, 2)
    decomp = decompress_complex_spec(comp, power=0.3)
    err = float(np.max(np.abs(spec - decomp)))
    assert err < 1e-4


def test_universal_stft_mag_asr_converters():
    rng = np.random.default_rng(5)
    wav = rng.normal(0.0, 0.1, size=(16000,)).astype(np.float32)
    stft = CausalSTFT(n_fft=512, win_length=400, hop_length=160)
    mag = np.abs(stft.stft(wav))
    t_len = mag.shape[0]

    w128 = stft_mag_to_whisper_mel(mag, n_mels=128, n_fft=512)
    q128 = convert_stft_mag_for_asr(mag, "qwen3-asr", n_fft=512)
    w80 = convert_stft_mag_for_asr(mag, "whisper_80", n_fft=512)
    n128 = stft_mag_to_nemo_mel(mag, n_mels=128, n_fft=512)
    k80 = stft_mag_to_kaldi_fbank(mag, n_mels=80, n_fft=512)

    assert w128.shape == (t_len, 128)
    assert np.allclose(w128, q128, atol=1e-6)
    assert w80.shape == (t_len, 80)
    assert n128.shape == (t_len, 128)
    assert k80.shape == (t_len, 80)
    for arr in (w128, w80, n128, k80):
        assert np.all(np.isfinite(arr))


def test_frequency_domain_preemphasis_matches_time_domain():
    rng = np.random.default_rng(11)
    wav = rng.normal(0.0, 0.2, size=(16000,)).astype(np.float32)
    preemph = 0.97
    emph_time = np.empty_like(wav)
    emph_time[0] = wav[0]
    emph_time[1:] = wav[1:] - preemph * wav[:-1]

    stft = CausalSTFT(n_fft=512, win_length=400, hop_length=160)
    # Time-domain preemphasized Mel vs frequency-domain preemphasized Mel
    fbank_from_raw = stft_mag_to_kaldi_fbank(np.abs(stft.stft(wav)), n_mels=80, n_fft=512)
    fbank_from_time = stft_mag_to_kaldi_fbank(
        np.abs(stft.stft(emph_time)), n_mels=80, n_fft=512, preemph=0.0
    )
    # Check high correlation across interior frames (ignoring boundary edge frames)
    a = fbank_from_raw[5:-5].reshape(-1)
    b = fbank_from_time[5:-5].reshape(-1)
    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr > 0.995, f"Preemphasis correlation too low: {corr}"
