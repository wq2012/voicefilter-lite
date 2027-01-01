"""vflite: Open-source streaming & offline VoiceFilter-Lite for modern ASR.

Base runtime imports require ZERO JAX, ZERO PyTorch, and ZERO TensorFlow
(only NumPy, SciPy, SoundFile, PyYAML, and ONNX Runtime).
"""

from vflite.audio_frontend import (
    CausalSTFT,
    StreamingSTFTState,
    build_mel_filterbank,
    compress_complex_spec,
    convert_stft_mag_for_asr,
    decompress_complex_spec,
    stft_mag_to_kaldi_fbank,
    stft_mag_to_nemo_mel,
    stft_mag_to_qwen_mel,
    stft_mag_to_whisper_mel,
)
from vflite.configs import (
    AudioConfig,
    DataConfig,
    LossConfig,
    ModelConfig,
    SpeakerConfig,
    TrainConfig,
    VFLiteConfig,
)
from vflite.runtime import (
    ONNXVoiceFilterLite,
    PRETRAINED_VFLITE_MODELS,
    PretrainedVFLiteSpec,
    StreamingRuntimeState,
)
from vflite.speakers import (
    CustomEmbeddingEncoder,
    ONNXSpeakerEncoder,
    PRETRAINED_SPEAKER_ENCODERS,
    SpeakerEncoder,
    SpeakerEncoderSpec,
    load_audio_16k,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AudioConfig",
    "CausalSTFT",
    "CustomEmbeddingEncoder",
    "DataConfig",
    "LossConfig",
    "ModelConfig",
    "ONNXSpeakerEncoder",
    "ONNXVoiceFilterLite",
    "PRETRAINED_SPEAKER_ENCODERS",
    "PRETRAINED_VFLITE_MODELS",
    "PretrainedVFLiteSpec",
    "SpeakerConfig",
    "SpeakerEncoder",
    "SpeakerEncoderSpec",
    "StreamingRuntimeState",
    "StreamingSTFTState",
    "TrainConfig",
    "VFLiteConfig",
    "build_mel_filterbank",
    "compress_complex_spec",
    "convert_stft_mag_for_asr",
    "decompress_complex_spec",
    "load_audio_16k",
    "stft_mag_to_kaldi_fbank",
    "stft_mag_to_nemo_mel",
    "stft_mag_to_qwen_mel",
    "stft_mag_to_whisper_mel",
]
