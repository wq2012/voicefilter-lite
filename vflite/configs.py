"""Configuration dataclasses and YAML serialization for vflite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import yaml

VALID_BACKBONES = ("lstm", "cond_conformer")
VALID_OUTPUT_MODES = ("waveform_crm", "stft_mag", "mel128", "mel80")
VALID_CONDITIONING = ("film", "concat", "gated_film")
VALID_LICENSE_TIERS = ("permissive", "full_research")
VALID_MEL_VARIANTS = (
    "whisper_128",
    "whisper_80",
    "qwen_128",
    "nemo_128",
    "kaldi_80",
)


@dataclass
class AudioConfig:
    """Acoustic frontend parameters aligned across mainstream 16 kHz ASRs."""

    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms at 16 kHz
    window: str = "hann"
    power_compression: float = 0.3
    n_mels: int = 128
    mel_variant: str = "whisper_128"
    eps: float = 1e-7

    @property
    def freq_bins(self) -> int:
        return self.n_fft // 2 + 1


@dataclass
class SpeakerConfig:
    """Speaker embedding frontend and multi-user/adapter configuration."""

    default_encoder: str = "flaxspeaker_base"
    embedding_dim: int = 256
    encoder_dims: Dict[str, int] = field(
        default_factory=lambda: {
            "flaxspeaker_base": 256,
            "flaxspeaker_xl": 256,
            "wespeaker_resnet34": 256,
            "wespeaker_campplus": 512,
            "wespeaker_ecapa1024": 192,
        }
    )
    use_adapter: bool = True
    adapter_dim: int = 128
    multi_user: bool = True
    max_enrolled_speakers: int = 6
    attention_heads: int = 4


@dataclass
class ModelConfig:
    """Unified VoiceFilter-Lite V1 (TSE) + V2 (Joint AEC) architecture config."""

    backbone: str = "cond_conformer"
    output_mode: str = "waveform_crm"
    causal: bool = True
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 4
    conv_kernel_size: int = 7
    ffn_expansion: int = 4
    dropout: float = 0.05
    max_attention_cache_frames: int = 100
    conditioning_type: str = "gated_film"
    adaptive_suppression: bool = True
    enable_aec: bool = False
    crm_bound: float = 2.0


@dataclass
class LossConfig:
    """Multi-objective loss configuration including Asymmetric L2 & Mel loss."""

    asymmetric_alpha: float = 1.25
    spectral_weight: float = 1.0
    complex_weight: float = 1.0
    si_sdr_weight: float = 0.02
    mel_consistency_weight: float = 0.5
    noise_type_weight: float = 0.1
    target_absent_weight: float = 0.25
    speaker_attn_weight: float = 0.2


@dataclass
class DataConfig:
    """Layered multi-corpus dynamic mixture simulation parameters."""

    license_tier: str = "permissive"
    segment_seconds: float = 4.0
    enroll_seconds: float = 4.0
    clean_target_prob: float = 0.15
    one_interferer_prob: float = 0.35
    two_interferer_prob: float = 0.15
    noise_only_prob: float = 0.15
    interferer_and_noise_prob: float = 0.10
    target_absent_prob: float = 0.10
    sir_db_range: Tuple[float, float] = (-5.0, 15.0)
    snr_db_range: Tuple[float, float] = (0.0, 20.0)
    rir_prob: float = 0.5
    telephone_bw_prob: float = 0.1
    aec_prob: float = 0.5
    ser_db_range: Tuple[float, float] = (-10.0, 10.0)


@dataclass
class TrainConfig:
    """Optimizer, schedule, and checkpointing configuration."""

    batch_size: int = 32
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-2
    warmup_steps: int = 1500
    total_steps: int = 50000
    grad_clip_norm: float = 5.0
    ema_decay: float = 0.995
    eval_every_steps: int = 2000
    save_every_steps: int = 5000
    seed: int = 42
    freeze_backbone_for_adapter: bool = False


@dataclass
class VFLiteConfig:
    """Top-level configuration container for vflite."""

    name: str = "vflite_default"
    audio: AudioConfig = field(default_factory=AudioConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if self.model.backbone not in VALID_BACKBONES:
            raise ValueError(
                f"Unsupported backbone={self.model.backbone!r}; "
                f"expected one of {VALID_BACKBONES}"
            )
        if self.model.output_mode not in VALID_OUTPUT_MODES:
            raise ValueError(
                f"Unsupported output_mode={self.model.output_mode!r}; "
                f"expected one of {VALID_OUTPUT_MODES}"
            )
        if self.model.conditioning_type not in VALID_CONDITIONING:
            raise ValueError(
                f"Unsupported conditioning_type={self.model.conditioning_type!r}; "
                f"expected one of {VALID_CONDITIONING}"
            )
        if self.data.license_tier not in VALID_LICENSE_TIERS:
            raise ValueError(
                f"Unsupported license_tier={self.data.license_tier!r}; "
                f"expected one of {VALID_LICENSE_TIERS}"
            )
        if self.audio.mel_variant not in VALID_MEL_VARIANTS:
            raise ValueError(
                f"Unsupported mel_variant={self.audio.mel_variant!r}; "
                f"expected one of {VALID_MEL_VARIANTS}"
            )
        if self.audio.n_fft < self.audio.win_length:
            raise ValueError("audio.n_fft must be >= audio.win_length")
        if self.audio.hop_length <= 0 or self.audio.hop_length > self.audio.win_length:
            raise ValueError("audio.hop_length must be in (0, win_length]")
        prob_sum = (
            self.data.clean_target_prob
            + self.data.one_interferer_prob
            + self.data.two_interferer_prob
            + self.data.noise_only_prob
            + self.data.interferer_and_noise_prob
            + self.data.target_absent_prob
        )
        if abs(prob_sum - 1.0) > 1e-4:
            raise ValueError(
                f"Scenario probabilities in DataConfig must sum to 1.0, got {prob_sum:.6f}"
            )
        if self.model.output_mode == "mel128" and self.audio.n_mels != 128:
            raise ValueError("output_mode='mel128' requires audio.n_mels == 128")
        if self.model.output_mode == "mel80" and self.audio.n_mels != 80:
            raise ValueError("output_mode='mel80' requires audio.n_mels == 80")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for key in ("sir_db_range", "snr_db_range", "ser_db_range"):
            d["data"][key] = list(d["data"][key])
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "VFLiteConfig":
        data_dict = dict(raw.get("data", {}))
        for key in ("sir_db_range", "snr_db_range", "ser_db_range"):
            if key in data_dict:
                data_dict[key] = tuple(data_dict[key])
        cfg = cls(
            name=raw.get("name", "vflite_default"),
            audio=AudioConfig(**raw.get("audio", {})),
            speaker=SpeakerConfig(**raw.get("speaker", {})),
            model=ModelConfig(**raw.get("model", {})),
            loss=LossConfig(**raw.get("loss", {})),
            data=DataConfig(**data_dict),
            train=TrainConfig(**raw.get("train", {})),
        )
        cfg.validate()
        return cfg

    def save_yaml(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: Union[str, Path]) -> "VFLiteConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)
