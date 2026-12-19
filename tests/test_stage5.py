"""Unit tests for Stage 5: latent discovery, retrieval metrics, baselines, and plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")

from src.backbones import FeatureSplit
from src.config import ExperimentConfig, PathsConfig, SAEConfig
from src.evaluate import run_full_evaluation
from src.sae import TopKSAE
from src.train import train_sae
from src.visualize import (
    plot_latent_count_sweep,
    plot_latent_disentanglement,
    plot_method_comparison,
    plot_per_degradation_and_severity,
    plot_training_curves,
)


def _make_disentangled_feature_split(
    split_name: str,
    n_images: int,
    dim: int = 32,
    include_compound: bool = False,
    seed: int = 0,
) -> FeatureSplit:
    """Create a synthetic feature split where each degradation adds an orthogonal direction."""
    gen = torch.Generator().manual_seed(seed)
    clean_content = torch.randn(n_images, dim, generator=gen)
    # Zero out the last 4 coordinates of clean content so degradations live in clean orthogonal axes
    clean_content[:, -4:] = 0.0

    deg_directions = {
        "haze": torch.zeros(dim),
        "rain": torch.zeros(dim),
        "low_light": torch.zeros(dim),
        "blur": torch.zeros(dim),
    }
    deg_directions["haze"][-4] = 4.0
    deg_directions["rain"][-3] = 4.0
    deg_directions["low_light"][-2] = 4.0
    deg_directions["blur"][-1] = 4.0

    features_list: list[torch.Tensor] = []
    image_idx_list: list[int] = []
    image_id_list: list[str] = []
    deg_list: list[str] = []
    is_compound_list: list[bool] = []
    alpha_list: list[float] = []

    def _add(i: int, feat: torch.Tensor, deg: str, comp: bool, alpha: float) -> None:
        features_list.append(feat)
        image_idx_list.append(i)
        image_id_list.append(f"{i:06d}")
        deg_list.append(deg)
        is_compound_list.append(comp)
        alpha_list.append(alpha)

    for i in range(n_images):
        base = clean_content[i]
        _add(i, base, "clean", False, 0.0)
        for deg_name, vec in deg_directions.items():
            for alpha in (0.5, 1.0):
                _add(i, base + alpha * vec, deg_name, False, alpha)
        if include_compound:
            for d1, d2 in (("rain", "low_light"), ("haze", "blur")):
                for alpha in (0.5, 1.0):
                    _add(
                        i,
                        base + alpha * (deg_directions[d1] + deg_directions[d2]),
                        f"{d1}+{d2}",
                        True,
                        alpha,
                    )

    return FeatureSplit(
        split=split_name,
        features=torch.stack(features_list, dim=0),
        image_idx=torch.tensor(image_idx_list, dtype=torch.long),
        image_id=image_id_list,
        degradation=deg_list,
        is_compound=torch.tensor(is_compound_list, dtype=torch.bool),
        alpha=torch.tensor(alpha_list, dtype=torch.float32),
        metadata={"synthetic": True},
    )


def test_full_evaluation_and_plots(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="unit_test_eval",
        seed=42,
        smoke_test=True,
        device="cpu",
        paths=PathsConfig.for_local(tmp_path),
        sae=SAEConfig(expansion_factor=4, k=12, auxk_k=16, dead_token_threshold=200),
    )
    cfg.train.epochs = 12
    cfg.train.lr = 5e-3
    cfg.eval.latent_counts_to_sweep = (4, 8)

    train_split = _make_disentangled_feature_split("train", n_images=40, include_compound=False, seed=1)
    val_split = _make_disentangled_feature_split("val", n_images=16, include_compound=False, seed=2)
    test_split = _make_disentangled_feature_split("test", n_images=24, include_compound=True, seed=3)

    sae, history = train_sae(cfg, train_split, val_split, show_progress=False)
    results = run_full_evaluation(cfg, sae, val_split, test_split)

    # Check JSON & CSV artifacts were saved
    assert (cfg.paths.output_dir / f"{cfg.experiment_name}_eval_results.json").exists()
    assert (cfg.paths.output_dir / f"{cfg.experiment_name}_eval_summary.csv").exists()

    # SAE blind editing should beat unedited on cosine similarity to clean
    unedited_cos = results["methods"]["unedited"]["single_overall"]["cosine_to_clean"]
    sae_cos = results["methods"]["sae_blind"]["single_overall"]["cosine_to_clean"]
    assert sae_cos > unedited_cos

    # Clean No-Op control should remain very close to 1.0 cosine
    assert results["methods"]["sae_blind"]["clean_noop"]["cosine_to_clean"] > 0.90

    # Smoke-test all plotting functions saving to disk
    for fn, args, name in [
        (plot_training_curves, (history,), "train.png"),
        (plot_latent_disentanglement, (results,), "disentangle.png"),
        (plot_method_comparison, (results,), "comparison.png"),
        (plot_per_degradation_and_severity, (results,), "breakdown.png"),
        (plot_latent_count_sweep, (results,), "sweep.png"),
    ]:
        out_png = cfg.paths.output_dir / name
        fig = fn(*args, save_path=out_png)
        assert out_png.exists()
        matplotlib.pyplot.close(fig)
