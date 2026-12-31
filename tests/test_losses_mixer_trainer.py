"""Unit tests for losses, layered multi-corpus mixer, trainer, and Scheme B adapter freeze."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from vflite.configs import (
    AudioConfig,
    DataConfig,
    ModelConfig,
    SpeakerConfig,
    TrainConfig,
    VFLiteConfig,
)
from vflite.losses import asymmetric_l2_loss, safe_si_sdr_loss
from vflite.mixer import (
    DynamicMixtureGenerator,
    ShardedAudioPool,
    UtteranceEntry,
    load_manifest_jsonl,
    make_sharded_waveform_loader,
    save_manifest_jsonl,
)
from vflite.trainer import (
    create_train_state,
    load_checkpoint_params,
    make_train_step,
    run_training_loop,
)


def test_asymmetric_l2_penalizes_over_suppression_more():
    target = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    over_suppressed = jnp.array([0.5, 0.5, 0.5], dtype=jnp.float32)  # pred < target
    under_suppressed = jnp.array([1.5, 1.5, 1.5], dtype=jnp.float32)  # pred > target

    loss_over = float(asymmetric_l2_loss(over_suppressed, target, alpha=2.5))
    loss_under = float(asymmetric_l2_loss(under_suppressed, target, alpha=2.5))
    assert np.isclose(loss_over, 2.5 * loss_under, rtol=1e-5)


def test_safe_si_sdr_skips_target_absent():
    tgt = jnp.stack([jnp.sin(jnp.linspace(0, 10, 1600)), jnp.zeros((1600,))])
    est = jnp.stack([tgt[0] * 0.9, jnp.ones((1600,)) * 0.01])
    present = jnp.array([1.0, 0.0], dtype=jnp.float32)
    loss = float(safe_si_sdr_loss(est, tgt, present))
    assert np.isfinite(loss) and loss < -10.0


def test_manifest_license_tier_filtering(tmp_path):
    entries = [
        UtteranceEntry("a.wav", "s1", "librispeech", "clean_target", 3.0, "permissive"),
        UtteranceEntry("b.wav", "s2", "voxceleb1", "interferer", 4.0, "full_research"),
    ]
    manifest = tmp_path / "m.jsonl"
    save_manifest_jsonl(entries, manifest)

    perm = load_manifest_jsonl(manifest, license_tier="permissive")
    full = load_manifest_jsonl(manifest, license_tier="full_research")
    assert len(perm) == 1 and perm[0].corpus == "librispeech"
    assert len(full) == 2


def _synthetic_waveform_loader(path: str) -> np.ndarray:
    seed = abs(hash(path)) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    freq = float(rng.uniform(180.0, 480.0))
    return (0.15 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_dynamic_mixer_and_training_step_with_aec(tmp_path):
    cfg = VFLiteConfig(
        name="mini_train_test",
        audio=AudioConfig(n_fft=64, win_length=40, hop_length=16, n_mels=128),
        speaker=SpeakerConfig(
            default_encoder="flaxspeaker_base",
            embedding_dim=16,
            encoder_dims={"flaxspeaker_base": 16},
            use_adapter=True,
            adapter_dim=8,
            multi_user=True,
            max_enrolled_speakers=3,
            attention_heads=2,
        ),
        model=ModelConfig(
            backbone="cond_conformer",
            output_mode="waveform_crm",
            causal=True,
            d_model=16,
            num_layers=1,
            num_heads=2,
            conv_kernel_size=3,
            ffn_expansion=2,
            dropout=0.0,
            max_attention_cache_frames=8,
            enable_aec=True,
        ),
        data=DataConfig(segment_seconds=0.2, rir_prob=0.5, aec_prob=1.0),
        train=TrainConfig(
            batch_size=2,
            learning_rate=1e-3,
            warmup_steps=1,
            total_steps=3,
            save_every_steps=0,
        ),
    )
    cfg.validate()

    entries = [
        UtteranceEntry(f"spk_{i}_utt_{j}.wav", f"spk_{i}", "librispeech", "clean_target", 1.0)
        for i in range(4)
        for j in range(2)
    ]
    gen = DynamicMixtureGenerator(
        cfg,
        clean_targets=entries,
        waveform_loader=_synthetic_waveform_loader,
        seed=7,
    )
    batch = gen.sample_batch(2)
    assert "ref_features" in batch
    assert batch["speaker_embs"].shape == (2, 3, 16)

    res = run_training_loop(
        cfg, gen.sample_batch, tmp_path / "run_out", num_steps=3, log_every=1
    )
    assert res.final_step == 3
    assert np.isfinite(res.final_metrics["loss_total"])

    state0 = create_train_state(cfg, jax.random.PRNGKey(0), batch)
    restored_params, step = load_checkpoint_params(res.checkpoint_path, state0.params)
    assert step == 3
    assert jax.tree_util.tree_structure(restored_params) == jax.tree_util.tree_structure(
        state0.params
    )


def test_scheme_b_freeze_backbone_updates_only_adapter():
    cfg = VFLiteConfig(
        name="adapter_freeze_test",
        audio=AudioConfig(n_fft=64, win_length=40, hop_length=16),
        speaker=SpeakerConfig(
            default_encoder="flaxspeaker_base",
            embedding_dim=16,
            encoder_dims={"flaxspeaker_base": 16},
            use_adapter=True,
            adapter_dim=8,
            multi_user=True,
            max_enrolled_speakers=2,
            attention_heads=2,
        ),
        model=ModelConfig(
            backbone="cond_conformer",
            output_mode="stft_mag",
            causal=True,
            d_model=16,
            num_layers=1,
            num_heads=2,
            conv_kernel_size=3,
            ffn_expansion=2,
            dropout=0.0,
            max_attention_cache_frames=8,
        ),
        data=DataConfig(segment_seconds=0.2),
        train=TrainConfig(
            batch_size=2,
            learning_rate=1e-2,
            warmup_steps=0,
            total_steps=5,
            freeze_backbone_for_adapter=True,
        ),
    )
    entries = [
        UtteranceEntry(f"s{i}_{j}.wav", f"s{i}", "librispeech", "clean_target", 1.0)
        for i in range(4)
        for j in range(2)
    ]
    gen = DynamicMixtureGenerator(
        cfg, clean_targets=entries, waveform_loader=_synthetic_waveform_loader, seed=1
    )
    batch = gen.sample_batch(2)
    state = create_train_state(cfg, jax.random.PRNGKey(0), batch)
    before = jax.tree_util.tree_map(np.array, state.params)

    step_fn = make_train_step(cfg, use_pmap=False)
    j_batch = {k: jnp.asarray(v) for k, v in batch.items() if k not in ("noisy_wav", "target_wav")}
    new_state, _ = step_fn(state, j_batch, jax.random.PRNGKey(1))
    after = jax.tree_util.tree_map(np.array, new_state.params)

    # Backbone weights must remain bit-for-bit identical; adapter weights must change.
    backbone_diff = float(
        np.max(np.abs(before["input_proj"]["kernel"] - after["input_proj"]["kernel"]))
    )
    adapter_diff = float(
        np.max(
            np.abs(
                before["speaker_adapter_flaxspeaker_base"]["proj_in"]["kernel"]
                - after["speaker_adapter_flaxspeaker_base"]["proj_in"]["kernel"]
            )
        )
    )
    assert backbone_diff == 0.0, f"Backbone changed unexpectedly: {backbone_diff}"
    assert adapter_diff > 0.0, "Adapter parameters did not update!"


def test_sharded_audio_pool_roundtrip(tmp_path):
    shard_path = tmp_path / "clean_shard_0000.npz"
    a1 = (np.sin(np.linspace(0, 10, 1600)) * 16000).astype(np.int16)
    a2 = (np.cos(np.linspace(0, 10, 2400)) * 16000).astype(np.int16)
    np.savez(
        shard_path,
        audio_int16=np.concatenate([a1, a2]),
        offsets=np.array([0, 1600, 4000], dtype=np.int64),
        speaker_ids=np.array(["s1", "s2"]),
        corpora=np.array(["librispeech", "voxceleb1"]),
        license_tiers=np.array(["permissive", "full_research"]),
    )
    pool_perm = ShardedAudioPool([shard_path], license_tier="permissive")
    pool_full = ShardedAudioPool([shard_path], license_tier="full_research")
    assert len(pool_perm.entries) == 1
    assert len(pool_full.entries) == 2

    loader = make_sharded_waveform_loader(pool_full)
    w1 = loader(pool_full.entries[0].audio_path)
    w2 = loader(pool_full.entries[1].audio_path)
    assert w1.shape == (1600,) and w2.shape == (2400,)
    assert np.allclose(w1, a1.astype(np.float32) / 32768.0, atol=1e-6)


def test_jax_differentiable_istft_matches_numpy():
    from vflite.audio_frontend import CausalSTFT, compress_complex_spec
    from vflite.losses import compressed_crm_to_wav_jax

    stft = CausalSTFT(512, 400, 160)
    rng = np.random.default_rng(42)
    wav = rng.normal(0.0, 0.1, size=(2, 8000)).astype(np.float32)
    specs = np.stack([compress_complex_spec(stft.stft(w), 0.3) for w in wav], axis=0)
    rec = np.asarray(compressed_crm_to_wav_jax(jnp.asarray(specs)))
    assert rec.shape == wav.shape
    assert np.max(np.abs(rec[:, 400:-400] - wav[:, 400:-400])) < 1e-4
