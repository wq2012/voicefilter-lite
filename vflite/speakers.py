"""Zero-JAX, zero-PyTorch ONNX speaker embedding frontends for vflite.

Supports multiple heterogeneous speaker encoders out-of-the-box using only
`onnxruntime`, `numpy`, `scipy`, and `soundfile`:
  1. FlaxSpeaker (`wq2012/univ_full_eres2conformer_base_diar`, `xl_diar_adapt`, ...)
  2. WeSpeaker (`ResNet34-LM`, `CAM++`, `ECAPA-TDNN` ONNX exports)
  3. Custom user-provided `SpeakerEncoder` plugin interface

Also provides enrollment utilities for single-user and multi-user (K >= 1)
target speaker pools.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from scipy import signal

from vflite.audio_frontend import (
    CausalSTFT,
    build_mel_filterbank,
    preemphasis_magnitude_response,
)


def l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def load_audio_16k(
    audio_or_path: Union[str, Path, np.ndarray],
    sample_rate: int = 16000,
) -> np.ndarray:
    """Load mono float32 waveform resampled to `sample_rate` using soundfile+scipy."""
    if isinstance(audio_or_path, (str, Path)):
        import soundfile as sf

        wav, orig_sr = sf.read(str(audio_or_path), dtype="float32")
        if wav.ndim == 2:
            wav = np.mean(wav, axis=1)
        if int(orig_sr) != int(sample_rate):
            gcd = np.gcd(int(orig_sr), int(sample_rate))
            up = int(sample_rate) // int(gcd)
            down = int(orig_sr) // int(gcd)
            wav = signal.resample_poly(wav, up, down).astype(np.float32)
        return np.asarray(wav, dtype=np.float32).reshape(-1)
    return np.asarray(audio_or_path, dtype=np.float32).reshape(-1)


def _extract_flaxspeaker_log_mel(
    wav: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_mels: int = 80,
    win_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    preemph: float = 0.97,
    log_offset: float = 1e-6,
    apply_cmvn: bool = True,
    cmvn_norm_vars: bool = False,
    apply_vad: bool = True,
    vad_top_db: float = 26.0,
    vad_snr_margin_db: float = 4.5,
) -> np.ndarray:
    """Pure-NumPy log-Mel + adaptive VAD + CMVN matching FlaxSpeaker ONNX runtime."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((1, n_mels), dtype=np.float32)

    peak = float(np.max(np.abs(x)))
    if peak > 1e-8:
        x = x / peak

    if preemph > 0.0 and x.size > 1:
        emphasized = np.empty_like(x)
        emphasized[0] = x[0]
        emphasized[1:] = x[1:] - np.float32(preemph) * x[:-1]
    else:
        emphasized = x

    stft = CausalSTFT(
        n_fft=n_fft, win_length=win_length, hop_length=hop_length, window="hann"
    )
    power = np.square(np.abs(stft.stft(emphasized))).astype(np.float32)
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=False,
        norm="slaney",
    )
    mel = np.matmul(power, mel_fb)
    feats = np.log(np.maximum(mel, 0.0) + np.float32(log_offset)).astype(np.float32)

    if apply_vad and feats.shape[0] > 4:
        frame_energy = np.mean(power, axis=-1)
        energy_db = 10.0 * np.log10(np.maximum(frame_energy, 1e-12))
        max_db = float(np.max(energy_db))
        noise_floor = float(np.percentile(energy_db, 15.0))
        thresh = max(max_db - float(vad_top_db), noise_floor + float(vad_snr_margin_db))
        active = energy_db >= thresh
        if int(np.sum(active)) >= max(8, int(0.1 * feats.shape[0])):
            feats = feats[active]

    if apply_cmvn and feats.shape[0] > 0:
        mean = np.mean(feats, axis=0, keepdims=True)
        feats = feats - mean
        if cmvn_norm_vars:
            std = np.std(feats, axis=0, keepdims=True) + np.float32(1e-6)
            feats = feats / std

    return feats.astype(np.float32)


def _extract_wespeaker_fbank(
    wav: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_mels: int = 80,
    win_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 512,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    preemph: float = 0.97,
) -> np.ndarray:
    """Pure-NumPy 80-dim Kaldi-compatible fbank + CMN matching WeSpeaker ONNX."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((1, n_mels), dtype=np.float32)

    # WeSpeaker Kaldi fbank scales waveform to int16 range (x * 32768).
    x_scaled = x * np.float32(32768.0)
    stft = CausalSTFT(
        n_fft=n_fft, win_length=win_length, hop_length=hop_length, window="povey"
    )
    mag = np.abs(stft.stft(x_scaled))
    gain = preemphasis_magnitude_response(n_fft=n_fft, preemph=preemph)
    power = np.square(mag * gain[None, :])
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=True,
        norm=None,
    )
    mel = np.matmul(power, mel_fb)
    feats = np.log(np.maximum(mel, 1e-10)).astype(np.float32)
    feats = feats - np.mean(feats, axis=0, keepdims=True)
    return feats.astype(np.float32)


@dataclass(frozen=True)
class SpeakerEncoderSpec:
    """Registry metadata for a supported pretrained speaker encoder."""

    encoder_id: str
    family: str  # "flaxspeaker" | "wespeaker"
    hf_repo_id: str
    onnx_filename: str
    embedding_dim: int
    license_name: str
    tier: str  # "lightweight" | "quality"


PRETRAINED_SPEAKER_ENCODERS: Dict[str, SpeakerEncoderSpec] = {
    "flaxspeaker_base": SpeakerEncoderSpec(
        encoder_id="flaxspeaker_base",
        family="flaxspeaker",
        hf_repo_id="wq2012/univ_full_eres2conformer_base_diar",
        onnx_filename="model_int8.onnx",
        embedding_dim=256,
        license_name="Apache-2.0",
        tier="lightweight",
    ),
    "flaxspeaker_base_fp32": SpeakerEncoderSpec(
        encoder_id="flaxspeaker_base_fp32",
        family="flaxspeaker",
        hf_repo_id="wq2012/univ_full_eres2conformer_base_diar",
        onnx_filename="model_fp32.onnx",
        embedding_dim=256,
        license_name="Apache-2.0",
        tier="lightweight",
    ),
    "flaxspeaker_xl": SpeakerEncoderSpec(
        encoder_id="flaxspeaker_xl",
        family="flaxspeaker",
        hf_repo_id="wq2012/univ_full_eres2conformer_xl_diar_adapt",
        onnx_filename="model_int8.onnx",
        embedding_dim=256,
        license_name="Apache-2.0",
        tier="quality",
    ),
    "wespeaker_resnet34": SpeakerEncoderSpec(
        encoder_id="wespeaker_resnet34",
        family="wespeaker",
        hf_repo_id="Wespeaker/wespeaker-voxceleb-resnet34-LM",
        onnx_filename="voxceleb_resnet34_LM.onnx",
        embedding_dim=256,
        license_name="CC-BY-4.0",
        tier="quality",
    ),
    "wespeaker_campplus": SpeakerEncoderSpec(
        encoder_id="wespeaker_campplus",
        family="wespeaker",
        hf_repo_id="Wespeaker/wespeaker-voxceleb-campplus-LM",
        onnx_filename="voxceleb_CAM++_LM.onnx",
        embedding_dim=512,
        license_name="CC-BY-4.0",
        tier="lightweight",
    ),
    "wespeaker_ecapa1024": SpeakerEncoderSpec(
        encoder_id="wespeaker_ecapa1024",
        family="wespeaker",
        hf_repo_id="Wespeaker/wespeaker-voxceleb-ecapa-tdnn1024-LM",
        onnx_filename="voxceleb_ECAPA1024_LM.onnx",
        embedding_dim=192,
        license_name="CC-BY-4.0",
        tier="quality",
    ),
}


class SpeakerEncoder(ABC):
    """Abstract interface for pluggable speaker embedding extractors."""

    encoder_id: str
    embedding_dim: int

    @abstractmethod
    def embed(
        self, audio_or_path: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        """Return L2-normalized float32 speaker embedding `(embedding_dim,)`."""

    def enroll_multi_user(
        self,
        enrollment_audios: Sequence[Union[str, Path, np.ndarray]],
        max_speakers: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract stacked embeddings `(K, D)` and binary validity mask `(K,)`."""
        if len(enrollment_audios) == 0:
            raise ValueError("enrollment_audios must contain at least one utterance")
        embs = [self.embed(item) for item in enrollment_audios]
        stacked = np.stack(embs, axis=0).astype(np.float32)
        k = stacked.shape[0]
        if max_speakers is None or k == max_speakers:
            return stacked, np.ones((k,), dtype=np.float32)
        if k > max_speakers:
            raise ValueError(
                f"Got {k} enrolled speakers, exceeding max_speakers={max_speakers}"
            )
        pad = np.zeros((max_speakers - k, stacked.shape[1]), dtype=np.float32)
        mask = np.concatenate(
            [np.ones((k,), dtype=np.float32), np.zeros((max_speakers - k,), dtype=np.float32)],
            axis=0,
        )
        return np.concatenate([stacked, pad], axis=0), mask


class ONNXSpeakerEncoder(SpeakerEncoder):
    """Zero-JAX ONNX Runtime wrapper supporting FlaxSpeaker and WeSpeaker."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        *,
        family: str = "flaxspeaker",
        encoder_id: str = "custom",
        sample_rate: int = 16000,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 2,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.family = family.lower()
        if self.family not in ("flaxspeaker", "wespeaker"):
            raise ValueError(f"Unsupported speaker encoder family: {family!r}")
        self.encoder_id = encoder_id
        self.sample_rate = int(sample_rate)

        if "campplus" in self.encoder_id.lower() or "cam++" in self.onnx_path.lower():
            try:
                ver_parts = tuple(int(p) for p in ort.__version__.split(".")[:2])
            except Exception:
                ver_parts = (0, 0)
            if ver_parts < (1, 24):
                warnings.warn(
                    f"onnxruntime=={ort.__version__} is known to miscompile "
                    f"WeSpeaker CAM++-LM dynamic pooling nodes, degrading speaker "
                    f"discrimination. Upgrade to onnxruntime>=1.24 (verified on 1.32) "
                    f"or use flaxspeaker_base / wespeaker_resnet34 / wespeaker_ecapa1024.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        self.embedding_dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else 256

    @classmethod
    def from_pretrained(
        cls,
        encoder_id: str = "flaxspeaker_base",
        *,
        local_model_dir: Optional[Union[str, Path]] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> "ONNXSpeakerEncoder":
        if encoder_id not in PRETRAINED_SPEAKER_ENCODERS:
            raise ValueError(
                f"Unknown encoder_id={encoder_id!r}; available: "
                f"{sorted(PRETRAINED_SPEAKER_ENCODERS)}"
            )
        spec = PRETRAINED_SPEAKER_ENCODERS[encoder_id]
        if local_model_dir is not None:
            local_onnx = Path(local_model_dir) / spec.onnx_filename
            if local_onnx.is_file():
                return cls(
                    local_onnx,
                    family=spec.family,
                    encoder_id=spec.encoder_id,
                    providers=providers,
                )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=spec.hf_repo_id, filename=spec.onnx_filename
        )
        return cls(
            downloaded,
            family=spec.family,
            encoder_id=spec.encoder_id,
            providers=providers,
        )

    def extract_features(
        self, audio_or_path: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        wav = load_audio_16k(audio_or_path, sample_rate=self.sample_rate)
        if self.family == "flaxspeaker":
            return _extract_flaxspeaker_log_mel(wav, sample_rate=self.sample_rate)
        return _extract_wespeaker_fbank(wav, sample_rate=self.sample_rate)

    def embed(
        self, audio_or_path: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        feats = self.extract_features(audio_or_path)
        inp = feats[None, :, :].astype(np.float32)  # (1, T, 80)
        outputs = self.session.run([self.output_name], {self.input_name: inp})
        emb = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        return l2_normalize(emb)


class CustomEmbeddingEncoder(SpeakerEncoder):
    """Wrap any user-supplied callable `fn(wav_16k) -> np.ndarray` as a SpeakerEncoder."""

    def __init__(
        self,
        embed_fn,
        embedding_dim: int,
        encoder_id: str = "custom",
        sample_rate: int = 16000,
    ) -> None:
        self._embed_fn = embed_fn
        self.embedding_dim = int(embedding_dim)
        self.encoder_id = encoder_id
        self.sample_rate = int(sample_rate)

    def embed(
        self, audio_or_path: Union[str, Path, np.ndarray]
    ) -> np.ndarray:
        wav = load_audio_16k(audio_or_path, sample_rate=self.sample_rate)
        emb = np.asarray(self._embed_fn(wav), dtype=np.float32).reshape(-1)
        return l2_normalize(emb)
