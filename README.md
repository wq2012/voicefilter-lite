# `vflite` — Open-Source Streaming & Offline VoiceFilter-Lite for Modern ASR

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**This is not an officially supported Google product.**

`vflite` (`wq2012/voicefilter-lite`) is an open-source, practical, multi-mode target speaker extraction (TSE) and speech enhancement framework inspired by the **VoiceFilter-Lite**, **Multi-User VoiceFilter-Lite**, **Conditional Conformer**, and **Joint ASR Frontend (AEC + SE + TSE)** paper series—redesigned for modern streaming and offline open-source ASR ecosystems.

---

## Key Capabilities

- **Zero-JAX Production Runtime (`pip install vflite`)**: End-user inference depends only on `numpy`, `scipy`, `soundfile`, `pyyaml`, and `onnxruntime`—no JAX, PyTorch, or TensorFlow required at deployment time.
- **JAX/Flax Training (`pip install "vflite[train]"`)**: Multi-device `jax.pmap` training on TPU/GPU/CPU with EMA weights, Asymmetric L2 Loss, differentiable Whisper/Kaldi Mel consistency loss, and ONNX/TFLite FP32 & INT8 export.
- **Multiple Practical Output Modes**:
  1. **Waveform / Complex-STFT (`waveform_crm`)**: Reconstructs clean listenable 16 kHz audio via exact COLA-normalized causal Overlap-Add iSTFT; works with any downstream ASR.
  2. **Universal STFT-Magnitude (`stft_mag`)**: Zero-iSTFT enhanced magnitude spectrum with lossless/near-lossless linear conversion to **Whisper (80/128-Mel)**, **Qwen3-ASR (128-Mel)**, **NVIDIA Parakeet / Nemotron-Streaming (128-Mel)**, and **Sherpa-ONNX Streaming Zipformer (80-fbank)**.
  3. **Native Log-Mel (`mel128` / `mel80`)**: Ultra-lightweight direct ASR feature frontend.
- **Matched Temporal Modes**:
  - **Causal Streaming (`causal=True`)**: Sliding-window ALiBi attention + causal depthwise convs with explicit state tensors—mathematically verified offline-vs-streaming parity (`< 1e-4`), tailored for streaming ASRs (`sherpa-onnx` Zipformer, Nemotron-Streaming).
  - **Non-Causal Offline (`causal=False`)**: Full-context Conditional Conformer tailored for chunked/offline foundation ASRs (**Whisper `large-v3-turbo`**, **Qwen3-ASR**).
- **Multi-User & Pluggable Speaker Frontends**:
  - Attentive Speaker Pooling supporting $K \ge 1$ enrolled speakers + learnable dummy embedding for target-absent suppression.
  - Native zero-JAX ONNX runners for both **[FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker)** (`eres2conformer_base_diar` INT8 `8.2 MB`, `xl_diar_adapt`) and **WeSpeaker** (`ResNet34-LM`, `CAM++`), plus Scheme B swappable speaker adapters.
- **Unified V1 (TSE) + V2 (Joint AEC + SE + TSE)**: Enable far-end echo reference conditioning via `model.enable_aec: true`.
- **Two License-Tiered Data Tracks**: `permissive` (commercial-clean open corpora) and `full_research` (multi-corpus research track).

---

## Benchmarks & Pretrained Models

> Training and full 4-ASR benchmarks (Whisper `large-v3-turbo`, Qwen3-ASR, NVIDIA Nemotron-Speech-Streaming, and `sherpa-onnx` Streaming Zipformer) are currently **PENDING_EVALUATION** (in active development). Measured metrics and Hugging Face checkpoints will be published here upon completion of verified runs.

---

## Quick Start

### Install (Zero-JAX Runtime)

```bash
pip install -e .
```

### Install for JAX/Flax Training & Tests

```bash
pip install -e ".[train,dev]"
bash run_tests.sh
```

### CLI Usage

```bash
vflite info
vflite enroll --audio speaker_a.wav --output spk_a.npz --encoder flaxspeaker_base
vflite enhance \
  --model-onnx model_int8.onnx \
  --config config.yml \
  --input mixture.wav \
  --enroll-npz spk_a.npz \
  --output enhanced.wav \
  --asr-target whisper_128 kaldi_80 \
  --output-features asr_feats.npz
```

---

## Citations

If you use `vflite` or build on these architectures, please cite the relevant papers in [`CITATION.cff`](CITATION.cff):

- **VoiceFilter-Lite** (Interspeech 2020, [arXiv:2009.04323](https://arxiv.org/abs/2009.04323))
- **VoiceFilter** (Interspeech 2019, [arXiv:1810.04826](https://arxiv.org/abs/1810.04826))
- **Multi-user VoiceFilter-Lite** (ASRU 2021, [arXiv:2107.01201](https://arxiv.org/abs/2107.01201))
- **Closing the Gap between Single-User and Multi-User VoiceFilter-Lite** (Odyssey 2022, [arXiv:2202.12169](https://arxiv.org/abs/2202.12169))
- **Conditional Conformer** (ICASSP 2023)
- **Joint AEC + SE + TSE ASR Frontend** (ASRU 2021 [arXiv:2111.09935](https://arxiv.org/abs/2111.09935) & Interspeech 2022 [arXiv:2209.06410](https://arxiv.org/abs/2209.06410))
- **FlaxSpeaker** ([arXiv:2612.45261](https://arxiv.org/abs/2612.45261))
