"""Unit tests for Stage 4: TopKSAE mechanics, residual-preserving editing, and training."""

from __future__ import annotations

from pathlib import Path

import torch

from src.backbones import FeatureSplit
from src.config import ExperimentConfig, PathsConfig, SAEConfig
from src.sae import TopKSAE
from src.train import load_sae_checkpoint, train_sae


def _make_synthetic_split(
    split_name: str,
    n_samples: int = 128,
    dim: int = 32,
    seed: int = 0,
) -> FeatureSplit:
    gen = torch.Generator().manual_seed(seed)
    # Low-rank + sparse-ish structure so SAE quickly learns high R^2
    basis = torch.randn(16, dim, generator=gen)
    coeffs = torch.relu(torch.randn(n_samples, 16, generator=gen))
    features = coeffs @ basis + 0.05 * torch.randn(n_samples, dim, generator=gen)

    return FeatureSplit(
        split=split_name,
        features=features,
        image_idx=torch.arange(n_samples, dtype=torch.long),
        image_id=[f"{i:06d}" for i in range(n_samples)],
        degradation=["clean"] * n_samples,
        is_compound=torch.zeros(n_samples, dtype=torch.bool),
        alpha=torch.zeros(n_samples, dtype=torch.float32),
        metadata={"synthetic": True},
    )


def test_topk_sparsity_unit_norm_and_residual_edit() -> None:
    cfg = SAEConfig(expansion_factor=4, k=8, auxk_k=16, normalize_decoder=True)
    sae = TopKSAE(input_dim=32, cfg=cfg)
    x = torch.randn(16, 32)
    sae.init_from_data(x)

    out = sae(x)
    assert out.x_hat.shape == x.shape
    assert out.latents.shape == (16, 128)
    # Exact k-sparsity upper bound (<= k active per sample)
    active_per_sample = (out.latents > 0).sum(dim=-1)
    assert int(active_per_sample.max().item()) <= 8

    # Unit-norm decoder columns
    col_norms = sae.decoder.weight.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)

    # Empty suppression is an exact no-op
    noop = sae.edit_features(x, suppress_indices=[])
    assert torch.allclose(x, noop)

    # Suppressing an inactive latent for a sample leaves that sample untouched
    z = sae.encode(x)
    zero_latents = (z[0] == 0).nonzero(as_tuple=True)[0][:4]
    edited_inactive = sae.edit_features(x[:1], suppress_indices=zero_latents)
    assert torch.allclose(x[:1], edited_inactive, atol=1e-6)

    # Suppressing active latents modifies the representation
    active_latents = (z[0] > 0).nonzero(as_tuple=True)[0][:2]
    if active_latents.numel() > 0:
        edited_active = sae.edit_features(x[:1], suppress_indices=active_latents)
        assert not torch.allclose(x[:1], edited_active)


def test_train_sae_converges_and_checkpoints(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="unit_test_sae",
        seed=42,
        smoke_test=True,
        device="cpu",
        paths=PathsConfig.for_local(tmp_path),
    )
    cfg.train.epochs = 15
    cfg.train.lr = 1e-2

    train_split = _make_synthetic_split("train", n_samples=256, dim=32, seed=1)
    val_split = _make_synthetic_split("val", n_samples=64, dim=32, seed=2)

    model, history = train_sae(
        cfg=cfg,
        train_split=train_split,
        val_split=val_split,
        show_progress=False,
    )

    assert len(history) == 15
    assert history[-1]["train_mse"] < history[0]["train_mse"]

    ckpt_path = cfg.paths.checkpoint_dir / f"{cfg.experiment_name}_sae_best.pt"
    assert ckpt_path.exists()

    reloaded, payload = load_sae_checkpoint(ckpt_path, device="cpu")
    assert payload["input_dim"] == 32
    x = val_split.features[:8]
    assert torch.allclose(model.encode(x), reloaded.encode(x))
