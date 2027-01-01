#!/usr/bin/env python3
"""Adapt a frozen VoiceFilter-Lite Scheme B checkpoint to a new speaker encoder in seconds.

Reads paired `.npz` speaker embedding pools (e.g. `emb_flaxspeaker_base.npz` and
`emb_wespeaker_resnet34.npz`), fits a `SwappableSpeakerAdapter` using closed-form
Ridge composition + optional cosine distillation, attaches it to the 100%-frozen
backbone, and exports standalone FP32/INT8 ONNX (and optional TFLite) models.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from vflite.adapter_align import align_swappable_speaker_adapter
from vflite.configs import VFLiteConfig
from vflite.export import export_to_onnx, export_to_tflite
from vflite.models import VoiceFilterLite
from vflite.trainer import load_checkpoint_params


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-audio Scheme B speaker adapter alignment and ONNX/TFLite export."
    )
    parser.add_argument("--base-ckpt", required=True, help="Frozen Flax .msgpack checkpoint.")
    parser.add_argument("--base-config", required=True, help="Base model config.yml.")
    parser.add_argument("--base-encoder", default="flaxspeaker_base")
    parser.add_argument("--base-embeddings", required=True, help="Base speaker .npz pool.")
    parser.add_argument("--new-encoder", required=True, help="Target encoder ID.")
    parser.add_argument("--new-embeddings", required=True, help="New speaker .npz pool.")
    parser.add_argument("--output-dir", required=True, help="Directory for exported ONNX/TFLite.")
    parser.add_argument("--config-out", required=True, help="Path to write adapted config.yml.")
    parser.add_argument("--ridge-lambda", type=float, default=5.0)
    parser.add_argument("--refine-steps", type=int, default=150)
    parser.add_argument("--skip-tflite", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    base_cfg = VFLiteConfig.load_yaml(args.base_config)
    base_model = VoiceFilterLite(cfg=base_cfg)
    k_max = base_cfg.speaker.max_enrolled_speakers if base_cfg.speaker.multi_user else 1
    base_dim = int(
        base_cfg.speaker.encoder_dims.get(args.base_encoder, base_cfg.speaker.embedding_dim)
    )
    mode = base_cfg.model.output_mode
    x_sh = (
        (1, 16, base_cfg.audio.freq_bins, 2)
        if mode == "waveform_crm"
        else (1, 16, base_cfg.audio.freq_bins)
    )
    dummy_x = jnp.zeros(x_sh, dtype=jnp.float32)
    dummy_ref = jnp.zeros(x_sh, dtype=jnp.float32) if base_cfg.model.enable_aec else None
    dummy_e = jnp.zeros((1, k_max, base_dim), dtype=jnp.float32)
    dummy_m = jnp.ones((1, k_max), dtype=jnp.float32)
    tpl = base_model.init(
        {"params": jax.random.PRNGKey(0)},
        dummy_x,
        dummy_e,
        dummy_m,
        ref_features=dummy_ref,
        encoder_name=args.base_encoder,
        deterministic=True,
    )["params"]
    base_params, base_step = load_checkpoint_params(args.base_ckpt, tpl, use_ema=True)
    base_ad_key = f"speaker_adapter_{args.base_encoder}"
    if base_ad_key not in base_params:
        raise KeyError(f"Expected {base_ad_key!r} in base checkpoint params.")

    base_embs = np.load(args.base_embeddings)
    new_embs = np.load(args.new_embeddings)
    common_keys = sorted(set(base_embs.files) & set(new_embs.files))
    # Deterministic speaker-level shuffle so the held-out tail split covers all corpora.
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common_keys))
    common_keys = [common_keys[int(i)] for i in perm]
    xs, ys = [], []
    for k in common_keys:
        be, ne = base_embs[k], new_embs[k]
        for i in range(min(len(be), len(ne))):
            xs.append(ne[i])
            ys.append(be[i])
    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)
    new_dim = int(x_arr.shape[-1])

    aligned_ad, align_metrics = align_swappable_speaker_adapter(
        base_params[base_ad_key],
        x_arr,
        y_arr,
        adapter_dim=base_cfg.speaker.adapter_dim,
        ridge_lambda=args.ridge_lambda,
        refine_steps=args.refine_steps,
        val_fraction=0.15,
    )
    align_sec = round(time.monotonic() - t0, 2)
    print(
        f"[ALIGNED] {args.new_encoder} ({new_dim}-D -> {base_cfg.speaker.adapter_dim}-D) "
        f"in {align_sec}s | metrics={json.dumps(align_metrics)}",
        flush=True,
    )

    adapted_cfg = copy.deepcopy(base_cfg)
    adapted_cfg.name = f"v1_scheme_b_adapter_{args.new_encoder}"
    adapted_cfg.speaker.default_encoder = args.new_encoder
    adapted_cfg.speaker.embedding_dim = new_dim
    adapted_cfg.speaker.encoder_dims[args.new_encoder] = new_dim
    Path(args.config_out).parent.mkdir(parents=True, exist_ok=True)
    adapted_cfg.save_yaml(args.config_out)

    merged_params = dict(base_params)
    merged_params[f"speaker_adapter_{args.new_encoder}"] = aligned_ad

    out_dir = Path(args.output_dir)
    onnx_rep = export_to_onnx(
        cfg=adapted_cfg,
        params=merged_params,
        output_dir=out_dir,
        encoder_name=args.new_encoder,
        export_int8=True,
    )
    tflite_info = {}
    if not args.skip_tflite:
        tflite_info = export_to_tflite(
            cfg=adapted_cfg,
            params=merged_params,
            output_dir=out_dir,
            encoder_name=args.new_encoder,
            chunk_frames=4 if adapted_cfg.model.causal else 100,
            export_int8=True,
        )
        if "fp32_size_mb" in tflite_info:
            tflite_info["tflite_fp32_size_mb"] = tflite_info.pop("fp32_size_mb")
        if "int8_size_mb" in tflite_info:
            tflite_info["tflite_int8_size_mb"] = tflite_info.pop("int8_size_mb")

    summary = {
        "new_encoder": args.new_encoder,
        "base_step": base_step,
        "align_sec": align_sec,
        **align_metrics,
        **onnx_rep.__dict__,
        **tflite_info,
    }
    (out_dir / "alignment_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[EXPORTED] {args.new_encoder}: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
