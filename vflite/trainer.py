"""Multi-device (`jax.pmap`) and single-device JAX/Flax trainer for vflite.

Features:
  - AdamW + cosine warmup schedule + global gradient clipping + EMA parameters
  - Scheme B cross-encoder adapter fine-tuning (`freeze_backbone_for_adapter=True`)
  - Safe msgpack checkpointing & resume with full config persistence
  - Transparent JSONL training logs (only real measured step metrics)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

from flax import serialization
from flax.training import train_state
import jax
import jax.numpy as jnp
import numpy as np
import optax

from vflite.configs import VFLiteConfig
from vflite.losses import compute_vflite_loss, make_cosine_warmup_schedule
from vflite.models import VoiceFilterLite, count_parameters


class VFLiteTrainState(train_state.TrainState):
    """Flax TrainState extended with EMA parameters."""

    ema_params: Any


def _build_optimizer(
    cfg: VFLiteConfig, params: Any
) -> optax.GradientTransformation:
    schedule = make_cosine_warmup_schedule(
        learning_rate=cfg.train.learning_rate,
        min_learning_rate=cfg.train.min_learning_rate,
        warmup_steps=cfg.train.warmup_steps,
        total_steps=cfg.train.total_steps,
    )
    base_opt = optax.chain(
        optax.clip_by_global_norm(cfg.train.grad_clip_norm),
        optax.adamw(
            learning_rate=schedule,
            weight_decay=cfg.train.weight_decay,
        ),
    )
    if not cfg.train.freeze_backbone_for_adapter:
        return base_opt

    # Scheme B: freeze all parameters outside `speaker_adapter_*` modules.
    def _label_fn(path_keys, _leaf):
        for key in path_keys:
            name = str(getattr(key, "key", key))
            if name.startswith("speaker_adapter_"):
                return "train"
        return "freeze"

    labels = jax.tree_util.tree_map_with_path(_label_fn, params)
    return optax.multi_transform(
        {"train": base_opt, "freeze": optax.set_to_zero()}, labels
    )


def create_train_state(
    cfg: VFLiteConfig,
    rng: jax.Array,
    sample_batch: Dict[str, np.ndarray],
    *,
    encoder_name: Optional[str] = None,
) -> VFLiteTrainState:
    """Initialize VoiceFilterLite parameters, EMA copy, and optimizer."""
    model = VoiceFilterLite(cfg=cfg)
    init_rng, drop_rng = jax.random.split(rng)

    noisy = jnp.asarray(sample_batch["noisy_features"])
    spk = jnp.asarray(sample_batch["speaker_embs"])
    spk_mask = jnp.asarray(sample_batch["speaker_mask"])
    ref = (
        jnp.asarray(sample_batch["ref_features"])
        if "ref_features" in sample_batch
        else None
    )

    variables = model.init(
        {"params": init_rng, "dropout": drop_rng},
        noisy,
        spk,
        spk_mask,
        ref_features=ref,
        encoder_name=encoder_name,
        deterministic=False,
    )
    params = variables["params"]
    tx = _build_optimizer(cfg, params)
    return VFLiteTrainState.create(
        apply_fn=model.apply,
        params=params,
        ema_params=jax.tree_util.tree_map(jnp.copy, params),
        tx=tx,
    )


def make_train_step(
    cfg: VFLiteConfig,
    *,
    encoder_name: Optional[str] = None,
    use_pmap: bool = False,
) -> Callable[
    [VFLiteTrainState, Dict[str, jnp.ndarray], jax.Array],
    Tuple[VFLiteTrainState, Dict[str, jnp.ndarray]],
]:
    """Create compiled single-device or `jax.pmap` multi-device train step."""
    ema_decay = float(cfg.train.ema_decay)

    def _step(
        state: VFLiteTrainState,
        batch: Dict[str, jnp.ndarray],
        dropout_rng: jax.Array,
    ) -> Tuple[VFLiteTrainState, Dict[str, jnp.ndarray]]:
        ref = batch.get("ref_features", None)

        def loss_fn(params):
            outputs, _ = state.apply_fn(
                {"params": params},
                batch["noisy_features"],
                batch["speaker_embs"],
                batch["speaker_mask"],
                ref_features=ref,
                encoder_name=encoder_name,
                deterministic=False,
                rngs={"dropout": dropout_rng},
            )
            return compute_vflite_loss(
                cfg,
                outputs,
                batch["target_features"],
                target_present=batch["target_present"],
                has_speech_interferer=batch.get("has_speech_interferer"),
                target_slot=batch.get("target_slot"),
                speaker_mask=batch.get("speaker_mask"),
            )

        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        if use_pmap:
            grads = jax.lax.pmean(grads, axis_name="devices")
            metrics = jax.lax.pmean(metrics, axis_name="devices")

        new_state = state.apply_gradients(grads=grads)
        new_ema = jax.tree_util.tree_map(
            lambda e, p: ema_decay * e + (1.0 - ema_decay) * p,
            state.ema_params,
            new_state.params,
        )
        new_state = new_state.replace(ema_params=new_ema)
        return new_state, metrics

    if use_pmap:
        return jax.pmap(_step, axis_name="devices")
    return jax.jit(_step)


def save_checkpoint(
    output_dir: Union[str, Path],
    cfg: VFLiteConfig,
    state: VFLiteTrainState,
    *,
    step: Optional[int] = None,
    replicated: bool = False,
) -> Path:
    """Save config, raw params, and EMA params to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out / "config.yml")

    params_host = (
        jax.tree_util.tree_map(lambda x: x[0], state.params)
        if replicated
        else state.params
    )
    ema_host = (
        jax.tree_util.tree_map(lambda x: x[0], state.ema_params)
        if replicated
        else state.ema_params
    )
    step_val = int(step if step is not None else (state.step[0] if replicated else state.step))

    ckpt_path = out / "flax_model.msgpack"
    payload = {
        "step": step_val,
        "params": params_host,
        "ema_params": ema_host,
    }
    ckpt_path.write_bytes(serialization.to_bytes(payload))
    (out / "checkpoint_meta.json").write_text(
        json.dumps(
            {
                "step": step_val,
                "num_params": count_parameters(params_host),
                "config_name": cfg.name,
                "output_mode": cfg.model.output_mode,
                "backbone": cfg.model.backbone,
                "causal": cfg.model.causal,
                "enable_aec": cfg.model.enable_aec,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ckpt_path


def load_checkpoint_params(
    ckpt_path: Union[str, Path],
    template_params: Any,
    *,
    use_ema: bool = True,
) -> Tuple[Any, int]:
    """Restore Flax parameters (EMA or raw) from a saved `flax_model.msgpack`."""
    raw_bytes = Path(ckpt_path).read_bytes()
    template = {"step": 0, "params": template_params, "ema_params": template_params}
    restored = serialization.from_bytes(template, raw_bytes)
    params = restored["ema_params"] if use_ema else restored["params"]
    return params, int(restored["step"])


@dataclass
class TrainRunResult:
    """Verified summary returned after a completed training run."""

    final_step: int
    num_params: int
    final_metrics: Dict[str, float]
    wall_time_sec: float
    checkpoint_path: str


def run_training_loop(
    cfg: VFLiteConfig,
    batch_fn: Callable[[int], Dict[str, np.ndarray]],
    output_dir: Union[str, Path],
    *,
    num_steps: Optional[int] = None,
    encoder_name: Optional[str] = None,
    log_every: int = 100,
) -> TrainRunResult:
    """Execute training loop across 1 device (CPU/GPU/TPU) or multi-device `pmap`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = int(num_steps if num_steps is not None else cfg.train.total_steps)

    devices = jax.local_devices()
    n_dev = len(devices)
    use_pmap = n_dev > 1 and (cfg.train.batch_size % n_dev == 0)

    rng = jax.random.PRNGKey(cfg.train.seed)
    init_batch = batch_fn(min(2, cfg.train.batch_size))
    state = create_train_state(cfg, rng, init_batch, encoder_name=encoder_name)
    num_params = count_parameters(state.params)

    if use_pmap:
        state = jax.device_put_replicated(state, devices)

    train_step = make_train_step(cfg, encoder_name=encoder_name, use_pmap=use_pmap)
    log_file = out / "train_log.jsonl"
    t0 = time.monotonic()
    last_metrics: Dict[str, float] = {}

    for step in range(1, steps + 1):
        rng, step_rng = jax.random.split(rng)
        np_batch = batch_fn(cfg.train.batch_size)
        if use_pmap:
            per_dev = cfg.train.batch_size // n_dev
            j_batch = {
                k: jnp.asarray(v).reshape((n_dev, per_dev) + v.shape[1:])
                for k, v in np_batch.items()
                if k not in ("noisy_wav", "target_wav")
            }
            step_rngs = jax.random.split(step_rng, n_dev)
            state, metrics = train_step(state, j_batch, step_rngs)
            last_metrics = {k: float(v[0]) for k, v in metrics.items()}
        else:
            j_batch = {
                k: jnp.asarray(v)
                for k, v in np_batch.items()
                if k not in ("noisy_wav", "target_wav")
            }
            state, metrics = train_step(state, j_batch, step_rng)
            last_metrics = {k: float(v) for k, v in metrics.items()}

        if step == 1 or step % log_every == 0 or step == steps:
            record = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                **last_metrics,
            }
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        if cfg.train.save_every_steps > 0 and step % cfg.train.save_every_steps == 0:
            save_checkpoint(out, cfg, state, step=step, replicated=use_pmap)

    ckpt_path = save_checkpoint(out, cfg, state, step=steps, replicated=use_pmap)
    return TrainRunResult(
        final_step=steps,
        num_params=num_params,
        final_metrics=last_metrics,
        wall_time_sec=time.monotonic() - t0,
        checkpoint_path=str(ckpt_path),
    )
