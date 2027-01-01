"""Zero-audio closed-form + distilled Scheme B cross-encoder speaker adapter alignment.

Adapts a converged, 100%-frozen VoiceFilter-Lite Scheme B backbone to any new
speaker embedding space (e.g., WeSpeaker ResNet34-LM 256-D, WeSpeaker CAM++-LM
512-D, WeSpeaker ECAPA-TDNN-1024 192-D, or a custom user encoder) in seconds on
a CPU without audio mixing, STFTs, or GPU/TPU retraining.

Method:
  1. Compute closed-form L2-regularized Ridge regression mapping raw L2-normalized
     embeddings of the new encoder `X_new (N, D_new)` into the base encoder's
     embedding space `Y_base (N, D_base)`.
  2. Compose the linear Ridge map analytically with the base `SwappableSpeakerAdapter`'s
     `proj_in` matrix and inherit its frozen `ln` and `proj_out` residual block.
  3. Optionally perform light AdamW cosine distillation (e.g., 150 steps on CPU)
     in the shared 128-D hypersphere to match the teacher adapter outputs `Z_teacher`.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from vflite.layers import SwappableSpeakerAdapter
from vflite.speakers import l2_normalize


def _fit_closed_form_adapter(
    base_adapter_params: Dict[str, Any],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    ridge_lambda: float,
) -> Dict[str, Any]:
    """Analytically compose Ridge(X_new -> Y_base) with base adapter proj_in."""
    n_tr = x_tr.shape[0]
    xtr_b = np.hstack([x_tr, np.ones((n_tr, 1), dtype=np.float32)])
    reg = float(ridge_lambda) * np.eye(xtr_b.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0  # do not regularize intercept
    w_ridge = np.linalg.solve(xtr_b.T @ xtr_b + reg, xtr_b.T @ y_tr)
    w_lin = w_ridge[:-1, :]  # (D_new, D_base)
    b_lin = w_ridge[-1, :]  # (D_base,)

    w_base_in = np.asarray(base_adapter_params["proj_in"]["kernel"], dtype=np.float32)
    b_base_in = np.asarray(base_adapter_params["proj_in"]["bias"], dtype=np.float32)
    return {
        "proj_in": {
            "kernel": jnp.asarray((w_lin @ w_base_in).astype(np.float32)),
            "bias": jnp.asarray((b_lin @ w_base_in + b_base_in).astype(np.float32)),
        },
        "ln": copy.deepcopy(base_adapter_params["ln"]),
        "proj_out": copy.deepcopy(base_adapter_params["proj_out"]),
    }


def align_swappable_speaker_adapter(
    base_adapter_params: Dict[str, Any],
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    *,
    adapter_dim: int = 128,
    ridge_lambda: float = 5.0,
    refine_steps: int = 150,
    refine_lr: float = 1e-3,
    refine_weight_decay: float = 5e-2,
    val_fraction: float = 0.1,
    auto_tune_lambda: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Fit a new `SwappableSpeakerAdapter` aligned to `base_adapter_params`.

    Args:
        base_adapter_params: Flax parameter dict of the converged teacher adapter
            (`speaker_adapter_<base_encoder>`).
        source_embeddings: Paired embeddings `(N, D_new)` from the new encoder.
        target_embeddings: Paired embeddings `(N, D_base)` from the base encoder
            extracted on the exact same enrollment utterances.
        adapter_dim: Shared Scheme B hypersphere dimension (default `128`).
        ridge_lambda: L2 regularization strength for closed-form Ridge projection.
        refine_steps: Maximum cosine distillation steps (0 = pure closed-form).
            When `val_fraction > 0`, early-stopping selects the exact step count
            (including 0) that maximizes held-out validation cosine similarity.
        refine_lr: AdamW peak learning rate for optional refinement.
        refine_weight_decay: AdamW weight decay for optional refinement.
        val_fraction: Tail fraction held out for validation & early stopping
            (0 to fit directly on all paired embeddings).
        auto_tune_lambda: If True and `val_fraction > 0`, evaluate a compact
            regularization grid around `ridge_lambda` on the validation split.

    Returns:
        `(aligned_adapter_params, metrics_dict)`
    """
    x_all = l2_normalize(np.asarray(source_embeddings, dtype=np.float32))
    y_all = l2_normalize(np.asarray(target_embeddings, dtype=np.float32))
    if x_all.ndim != 2 or y_all.ndim != 2 or x_all.shape[0] != y_all.shape[0]:
        raise ValueError(
            f"Expected paired 2D arrays with equal N, got {x_all.shape} and {y_all.shape}"
        )

    ad_mod = SwappableSpeakerAdapter(adapter_dim=adapter_dim)
    z_all = np.asarray(
        ad_mod.apply({"params": base_adapter_params}, jnp.asarray(y_all)),
        dtype=np.float32,
    )

    n = x_all.shape[0]
    n_val = int(round(n * val_fraction)) if val_fraction > 0.0 and n >= 20 else 0
    n_tr = n - n_val
    x_tr, y_tr, z_tr = x_all[:n_tr], y_all[:n_tr], z_all[:n_tr]
    x_va, z_va = (x_all[n_tr:], z_all[n_tr:]) if n_val > 0 else (x_tr, z_tr)

    # Step 1 & 2: Closed-form Ridge regression + analytic composition
    if auto_tune_lambda and n_val > 0:
        cand_lambdas = sorted(
            {float(ridge_lambda), 0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0}
        )
    else:
        cand_lambdas = [float(ridge_lambda)]

    best_lambda = float(ridge_lambda)
    closed_params = None
    closed_val_cos = -2.0
    x_va_j = jnp.asarray(x_va)
    for lam in cand_lambdas:
        cand_p = _fit_closed_form_adapter(base_adapter_params, x_tr, y_tr, lam)
        pred_va = np.asarray(ad_mod.apply({"params": cand_p}, x_va_j), dtype=np.float32)
        val_cos = float(np.mean(np.sum(pred_va * z_va, axis=-1)))
        if val_cos > closed_val_cos:
            closed_val_cos = val_cos
            closed_params = cand_p
            best_lambda = lam

    assert closed_params is not None
    best_params = closed_params
    best_val_cos = closed_val_cos
    best_step = 0

    # Step 3: Optional validation-gated cosine distillation refinement
    if refine_steps > 0:
        cur_params = copy.deepcopy(closed_params)
        lr_sched = optax.cosine_decay_schedule(
            init_value=float(refine_lr),
            decay_steps=max(int(refine_steps), 1),
            alpha=0.1,
        )
        opt = optax.adamw(
            learning_rate=lr_sched, weight_decay=float(refine_weight_decay)
        )
        opt_state = opt.init(cur_params)
        x_tr_j = jnp.asarray(x_tr)
        z_tr_j = jnp.asarray(z_tr)

        @jax.jit
        def _step(p, os_):
            def _loss(params):
                pred = ad_mod.apply({"params": params}, x_tr_j)
                return jnp.mean(1.0 - jnp.sum(pred * z_tr_j, axis=-1))

            loss, grads = jax.value_and_grad(_loss)(p)
            updates, os_ = opt.update(grads, os_, p)
            return optax.apply_updates(p, updates), os_, loss

        eval_every = 10 if n_val > 0 else int(refine_steps)
        for st in range(1, int(refine_steps) + 1):
            cur_params, opt_state, _ = _step(cur_params, opt_state)
            if st % eval_every == 0 or st == int(refine_steps):
                pred_va_ref = np.asarray(
                    ad_mod.apply({"params": cur_params}, x_va_j), dtype=np.float32
                )
                cur_val_cos = float(np.mean(np.sum(pred_va_ref * z_va, axis=-1)))
                if n_val == 0 or cur_val_cos > best_val_cos:
                    best_val_cos = cur_val_cos
                    best_params = copy.deepcopy(cur_params)
                    best_step = st
        ref_val_cos = best_val_cos
    else:
        ref_val_cos = closed_val_cos

    # Final refit on 100% of paired embeddings using the validated lambda & step count
    if val_fraction > 0.0 and n_val > 0:
        final_params, _ = align_swappable_speaker_adapter(
            base_adapter_params,
            x_all,
            y_all,
            adapter_dim=adapter_dim,
            ridge_lambda=best_lambda,
            refine_steps=best_step,
            refine_lr=refine_lr,
            refine_weight_decay=refine_weight_decay,
            val_fraction=0.0,
            auto_tune_lambda=False,
        )
    else:
        final_params = best_params

    metrics = {
        "num_pairs": float(n),
        "val_pairs": float(n_val),
        "best_ridge_lambda": float(best_lambda),
        "best_refine_steps": float(best_step),
        "closed_form_val_cos_128d": round(closed_val_cos, 5),
        "refined_val_cos_128d": round(ref_val_cos, 5),
        "final_val_cos_128d": round(best_val_cos, 5),
    }
    return final_params, metrics
