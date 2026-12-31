"""Production export of trained VoiceFilter-Lite Flax checkpoints to ONNX & TFLite.

Supports:
  - Stateful Streaming ONNX (`causal=True`): exports explicit `(state_in_*, state_out_*)`
    tensors alongside `(noisy_features, speaker_embs, speaker_mask[, ref_features])`
    with dynamic chunk time dimension `T`.
  - Offline ONNX (`causal=False`): exports dynamic-length `(B, T, ...)` graph.
  - Dynamic INT8 quantization via `onnxruntime.quantization.quantize_dynamic`.
  - TFLite FP32 / INT8 export via `jax2tf` + `tf.lite.TFLiteConverter`.
  - Automated numerical parity verification between JAX Flax and exported ONNX.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from vflite.configs import VFLiteConfig
from vflite.models import VoiceFilterLite, init_streaming_cache


def flatten_streaming_cache(
    cache: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[Any], Any]:
    """Flatten a nested streaming cache pytree into deterministic named tensor lists."""
    if cache is None:
        return [], [], None
    leaves, treedef = jax.tree_util.tree_flatten(cache)
    names = [f"state_in_{i:02d}" for i in range(len(leaves))]
    return names, leaves, treedef


@dataclass
class ExportReport:
    """Verified export artifact paths and measured numerical parity."""

    onnx_fp32_path: Optional[str]
    onnx_int8_path: Optional[str]
    tflite_fp32_path: Optional[str]
    tflite_int8_path: Optional[str]
    fp32_size_mb: Optional[float]
    int8_size_mb: Optional[float]
    fp32_max_abs_diff: Optional[float]
    fp32_cosine_fidelity: Optional[float]
    int8_cosine_fidelity: Optional[float]


def _cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < eps:
        return 1.0 if float(np.linalg.norm(af - bf)) < eps else 0.0
    return float(np.dot(af, bf) / denom)


def export_to_onnx(
    cfg: VFLiteConfig,
    params: Any,
    output_dir: Union[str, Path],
    *,
    encoder_name: Optional[str] = None,
    export_int8: bool = True,
    opset: int = 17,
    sample_frames: int = 16,
) -> ExportReport:
    """Export a Flax VoiceFilterLite model to dynamic-T ONNX (FP32 + optional INT8)."""
    from jax.experimental import jax2tf
    import tensorflow as tf
    import tf2onnx

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out / "config.yml")

    model = VoiceFilterLite(cfg=cfg)
    enc_key = encoder_name or cfg.speaker.default_encoder
    emb_dim = int(cfg.speaker.encoder_dims.get(enc_key, cfg.speaker.embedding_dim))
    k_max = cfg.speaker.max_enrolled_speakers if cfg.speaker.multi_user else 1
    mode = cfg.model.output_mode

    if mode == "waveform_crm":
        feat_shape = (1, None, cfg.audio.freq_bins, 2)
        sample_feat_shape = (1, sample_frames, cfg.audio.freq_bins, 2)
    elif mode == "stft_mag":
        feat_shape = (1, None, cfg.audio.freq_bins)
        sample_feat_shape = (1, sample_frames, cfg.audio.freq_bins)
    elif mode == "mel128":
        feat_shape = (1, None, 128)
        sample_feat_shape = (1, sample_frames, 128)
    else:
        feat_shape = (1, None, 80)
        sample_feat_shape = (1, sample_frames, 80)

    init_cache = init_streaming_cache(cfg, batch_size=1) if cfg.model.causal else None
    state_in_names, state_leaves, state_treedef = flatten_streaming_cache(init_cache)

    def _jax_forward(*args):
        idx = 0
        noisy = args[idx]
        idx += 1
        spk_embs = args[idx]
        idx += 1
        spk_mask = args[idx]
        idx += 1
        ref_feat = None
        if cfg.model.enable_aec:
            ref_feat = args[idx]
            idx += 1
        cache_in = None
        if state_treedef is not None:
            cache_in = jax.tree_util.tree_unflatten(state_treedef, list(args[idx:]))

        outputs, next_cache = model.apply(
            {"params": params},
            noisy,
            spk_embs,
            spk_mask,
            ref_features=ref_feat,
            cache=cache_in,
            encoder_name=enc_key,
            deterministic=True,
        )
        res = {"enhanced": outputs["enhanced"]}
        if state_treedef is not None and next_cache is not None:
            next_leaves, _ = jax.tree_util.tree_flatten(next_cache)
            for i, leaf in enumerate(next_leaves):
                res[f"state_out_{i:02d}"] = leaf
        return res

    poly_shapes = ["(1, T, ...)", None, None]
    input_specs = [
        tf.TensorSpec(shape=feat_shape, dtype=tf.float32, name="noisy_features"),
        tf.TensorSpec(shape=(1, k_max, emb_dim), dtype=tf.float32, name="speaker_embs"),
        tf.TensorSpec(shape=(1, k_max), dtype=tf.float32, name="speaker_mask"),
    ]
    if cfg.model.enable_aec:
        poly_shapes.append("(1, T, ...)")
        input_specs.append(
            tf.TensorSpec(shape=feat_shape, dtype=tf.float32, name="ref_features")
        )
    for name, leaf in zip(state_in_names, state_leaves):
        tf_dtype = tf.int32 if leaf.dtype == jnp.int32 else tf.float32
        poly_shapes.append(None)
        input_specs.append(
            tf.TensorSpec(shape=tuple(leaf.shape), dtype=tf_dtype, name=name)
        )

    tf_fn = jax2tf.convert(
        _jax_forward,
        polymorphic_shapes=poly_shapes,
        enable_xla=False,
    )
    tf_wrapped = tf.function(tf_fn, autograph=False)

    fp32_path = out / "model_fp32.onnx"
    tf2onnx.convert.from_function(
        tf_wrapped,
        input_signature=input_specs,
        opset=opset,
        output_path=str(fp32_path),
    )

    # Verify numerical fidelity against JAX on a random test input
    rng = np.random.default_rng(0)
    test_noisy = rng.normal(0.0, 0.2, size=sample_feat_shape).astype(np.float32)
    if mode == "stft_mag":
        test_noisy = np.abs(test_noisy)
    test_embs = rng.normal(0.0, 1.0, size=(1, k_max, emb_dim)).astype(np.float32)
    test_mask = np.ones((1, k_max), dtype=np.float32)
    test_ref = (
        rng.normal(0.0, 0.2, size=sample_feat_shape).astype(np.float32)
        if cfg.model.enable_aec
        else None
    )

    jax_out, _ = model.apply(
        {"params": params},
        jnp.asarray(test_noisy),
        jnp.asarray(test_embs),
        jnp.asarray(test_mask),
        ref_features=jnp.asarray(test_ref) if test_ref is not None else None,
        cache=init_cache,
        encoder_name=enc_key,
        deterministic=True,
    )
    jax_enh = np.asarray(jax_out["enhanced"], dtype=np.float32)

    from vflite.runtime import ONNXVoiceFilterLite

    runner_fp32 = ONNXVoiceFilterLite(fp32_path, cfg)
    init_nn = runner_fp32.init_stream_state(1).nn_state if runner_fp32.is_stateful else None
    onnx_enh_fp32, _ = runner_fp32._run_nn(
        test_noisy[0],
        test_embs,
        test_mask,
        test_ref[0] if test_ref is not None else None,
        init_nn,
    )
    fp32_max_diff = float(np.max(np.abs(jax_enh[0] - onnx_enh_fp32)))
    fp32_cos = _cosine_sim(jax_enh[0], onnx_enh_fp32)
    fp32_mb = round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3)

    int8_path_str: Optional[str] = None
    int8_mb: Optional[float] = None
    int8_cos: Optional[float] = None
    if export_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out / "model_int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        runner_int8 = ONNXVoiceFilterLite(int8_path, cfg)
        init_nn8 = runner_int8.init_stream_state(1).nn_state if runner_int8.is_stateful else None
        onnx_enh_int8, _ = runner_int8._run_nn(
            test_noisy[0],
            test_embs,
            test_mask,
            test_ref[0] if test_ref is not None else None,
            init_nn8,
        )
        int8_path_str = str(int8_path)
        int8_mb = round(int8_path.stat().st_size / (1024.0 * 1024.0), 3)
        int8_cos = _cosine_sim(jax_enh[0], onnx_enh_int8)

    report = ExportReport(
        onnx_fp32_path=str(fp32_path),
        onnx_int8_path=int8_path_str,
        tflite_fp32_path=None,
        tflite_int8_path=None,
        fp32_size_mb=fp32_mb,
        int8_size_mb=int8_mb,
        fp32_max_abs_diff=fp32_max_diff,
        fp32_cosine_fidelity=fp32_cos,
        int8_cosine_fidelity=int8_cos,
    )
    (out / "export_report.json").write_text(
        json.dumps(report.__dict__, indent=2), encoding="utf-8"
    )
    return report


def export_to_tflite(
    cfg: VFLiteConfig,
    params: Any,
    output_dir: Union[str, Path],
    *,
    encoder_name: Optional[str] = None,
    chunk_frames: int = 4,
    export_int8: bool = True,
) -> Dict[str, Any]:
    """Export a Flax VoiceFilterLite model to fixed-chunk FP32 and INT8 TFLite."""
    from jax.experimental import jax2tf
    import tensorflow as tf

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out / "config.yml")

    model = VoiceFilterLite(cfg=cfg)
    enc_key = encoder_name or cfg.speaker.default_encoder
    emb_dim = int(cfg.speaker.encoder_dims.get(enc_key, cfg.speaker.embedding_dim))
    k_max = cfg.speaker.max_enrolled_speakers if cfg.speaker.multi_user else 1
    mode = cfg.model.output_mode

    if mode == "waveform_crm":
        feat_shape = (1, chunk_frames, cfg.audio.freq_bins, 2)
    elif mode == "stft_mag":
        feat_shape = (1, chunk_frames, cfg.audio.freq_bins)
    elif mode == "mel128":
        feat_shape = (1, chunk_frames, 128)
    else:
        feat_shape = (1, chunk_frames, 80)

    init_cache = init_streaming_cache(cfg, batch_size=1) if cfg.model.causal else None
    state_in_names, state_leaves, state_treedef = flatten_streaming_cache(init_cache)

    def _jax_forward(*args):
        idx = 0
        noisy = args[idx]
        idx += 1
        spk_embs = args[idx]
        idx += 1
        spk_mask = args[idx]
        idx += 1
        ref_feat = None
        if cfg.model.enable_aec:
            ref_feat = args[idx]
            idx += 1
        cache_in = None
        if state_treedef is not None:
            cache_in = jax.tree_util.tree_unflatten(state_treedef, list(args[idx:]))
        outputs, next_cache = model.apply(
            {"params": params},
            noisy,
            spk_embs,
            spk_mask,
            ref_features=ref_feat,
            cache=cache_in,
            encoder_name=enc_key,
            deterministic=True,
        )
        res = [outputs["enhanced"]]
        if state_treedef is not None and next_cache is not None:
            next_leaves, _ = jax.tree_util.tree_flatten(next_cache)
            res.extend(next_leaves)
        return tuple(res)

    input_specs = [
        tf.TensorSpec(shape=feat_shape, dtype=tf.float32, name="noisy_features"),
        tf.TensorSpec(shape=(1, k_max, emb_dim), dtype=tf.float32, name="speaker_embs"),
        tf.TensorSpec(shape=(1, k_max), dtype=tf.float32, name="speaker_mask"),
    ]
    if cfg.model.enable_aec:
        input_specs.append(
            tf.TensorSpec(shape=feat_shape, dtype=tf.float32, name="ref_features")
        )
    for name, leaf in zip(state_in_names, state_leaves):
        tf_dtype = tf.int32 if leaf.dtype == jnp.int32 else tf.float32
        input_specs.append(
            tf.TensorSpec(shape=tuple(leaf.shape), dtype=tf_dtype, name=name)
        )

    tf_fn = jax2tf.convert(_jax_forward, enable_xla=False)
    concrete = tf.function(tf_fn, autograph=False).get_concrete_function(*input_specs)

    conv_fp32 = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    fp32_bytes = conv_fp32.convert()
    fp32_path = out / "model_fp32.tflite"
    fp32_path.write_bytes(fp32_bytes)

    result: Dict[str, Any] = {
        "tflite_fp32_path": str(fp32_path),
        "fp32_size_mb": round(len(fp32_bytes) / (1024.0 * 1024.0), 3),
        "tflite_int8_path": None,
        "int8_size_mb": None,
    }
    if export_int8:
        conv_int8 = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
        int8_bytes = conv_int8.convert()
        int8_path = out / "model_int8.tflite"
        int8_path.write_bytes(int8_bytes)
        result["tflite_int8_path"] = str(int8_path)
        result["int8_size_mb"] = round(len(int8_bytes) / (1024.0 * 1024.0), 3)
    return result
