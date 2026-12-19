"""Publication-clean plotting utilities for SAE training, disentanglement, and retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.degradations import apply_degradation

METHOD_LABELS = {
    "unedited": "Unedited",
    "linear_blind": "Linear (Blind)",
    "linear_oracle": "Linear (Oracle)",
    "sae_blind": "SAE (Blind)",
}

METHOD_COLORS = {
    "unedited": "#7f8c8d",
    "linear_blind": "#e67e22",
    "linear_oracle": "#3498db",
    "sae_blind": "#2ecc71",
}


def _save_if_requested(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=180, bbox_inches="tight")


def plot_training_curves(
    history: Sequence[dict[str, float]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot SAE training/validation MSE, explained variance (R^2), L0, and dead latent %."""
    epochs = [h["epoch"] for h in history]
    train_mse = [h["train_mse"] for h in history]
    train_r2 = [h["train_r2"] for h in history]

    val_epochs = [h["epoch"] for h in history if "val_mse" in h]
    val_mse = [h["val_mse"] for h in history if "val_mse" in h]
    val_r2 = [h["val_r2"] for h in history if "val_r2" in h]
    val_dead = [h["val_dead_frac"] * 100.0 for h in history if "val_dead_frac" in h]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, train_mse, label="Train MSE", linewidth=2)
    if val_epochs:
        axes[0].plot(val_epochs, val_mse, "o-", label="Val MSE", linewidth=2)
    axes[0].set_title("Reconstruction MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_r2, label="Train R²", linewidth=2)
    if val_epochs:
        axes[1].plot(val_epochs, val_r2, "o-", label="Val R²", linewidth=2)
    axes[1].set_title("Explained Variance (R²)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("R²")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    if val_epochs:
        axes[2].plot(val_epochs, val_dead, "o-", color="#e74c3c", linewidth=2)
    axes[2].set_title("Dead Latents (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dead %")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_latent_disentanglement(
    eval_results: dict[str, Any],
    degradation_names: Sequence[str] = ("haze", "rain", "low_light", "blur"),
    max_latents: int = 20,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of severity correlation (corr_alpha) and clean vs. degraded fire rates."""
    diagnostics = eval_results.get("top_latent_diagnostics", [])[:max_latents]
    if not diagnostics:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No latent diagnostics available", ha="center", va="center")
        _save_if_requested(fig, save_path)
        return fig

    deg_list = [d for d in degradation_names if f"corr_{d}" in diagnostics[0]]
    latent_labels = [f"z[{row['latent_idx']}]" for row in diagnostics]

    corr_mat = np.array(
        [[row[f"corr_{d}"] for d in deg_list] for row in diagnostics], dtype=np.float32
    )
    clean_fire = np.array([row["fire_rate_clean"] for row in diagnostics], dtype=np.float32)
    max_deg_fire = np.array(
        [max(row[f"fire_{d}"] for d in deg_list) for row in diagnostics], dtype=np.float32
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, max(4.5, 0.35 * len(diagnostics))), gridspec_kw={"width_ratios": [2.2, 1.3]}
    )

    im = ax1.imshow(corr_mat, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax1.set_xticks(range(len(deg_list)))
    ax1.set_xticklabels(deg_list, rotation=20)
    ax1.set_yticks(range(len(latent_labels)))
    ax1.set_yticklabels(latent_labels)
    ax1.set_title("Discovered Latents: Severity Correlation (r with α)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    y_pos = np.arange(len(latent_labels))
    bar_h = 0.38
    ax2.barh(y_pos - bar_h / 2, clean_fire * 100.0, height=bar_h, label="Clean", color="#3498db")
    ax2.barh(y_pos + bar_h / 2, max_deg_fire * 100.0, height=bar_h, label="Max Degraded", color="#e74c3c")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("Fire Rate (%)")
    ax2.set_title("Clean vs. Degraded Firing")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_method_comparison(
    eval_results: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Grouped bar comparison of Recall@1 and Cosine Similarity across all methods."""
    methods = ["unedited", "linear_blind", "linear_oracle", "sae_blind"]
    methods = [m for m in methods if m in eval_results["methods"]]
    buckets = [
        ("single_overall", "Single Degradations\n(Blind Multi-Weather)"),
        ("compound_overall", "Held-Out Compound\n(Zero-Shot)"),
        ("clean_noop", "Clean No-Op\nControl"),
    ]
    buckets = [(k, lbl) for k, lbl in buckets if k in eval_results["methods"][methods[0]]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(buckets))
    width = 0.8 / max(len(methods), 1)

    for ax_idx, (metric_key, ylabel, title) in enumerate(
        [
            ("recall@1", "Recall@1", "Clean-Twin Retrieval (Recall@1)"),
            ("cosine_to_clean", "Cosine Similarity", "Alignment to Clean Oracle (Cosine)"),
        ]
    ):
        ax = axes[ax_idx]
        for m_i, m in enumerate(methods):
            vals = [eval_results["methods"][m][b_key][metric_key] for b_key, _ in buckets]
            offset = (m_i - (len(methods) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=METHOD_LABELS.get(m, m),
                color=METHOD_COLORS.get(m),
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in buckets])
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_per_degradation_and_severity(
    eval_results: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel breakdown: per-degradation Recall@1 and severity-alpha response curve."""
    methods = [m for m in ("unedited", "linear_blind", "linear_oracle", "sae_blind") if m in eval_results["methods"]]
    per_deg_keys = list(eval_results["methods"][methods[0]]["per_degradation"].keys())
    per_alpha_keys = list(eval_results["methods"][methods[0]]["per_alpha"].keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    # Left: Per-degradation Recall@1
    x = np.arange(len(per_deg_keys))
    width = 0.8 / max(len(methods), 1)
    for m_i, m in enumerate(methods):
        vals = [eval_results["methods"][m]["per_degradation"][d]["recall@1"] for d in per_deg_keys]
        offset = (m_i - (len(methods) - 1) / 2.0) * width
        ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=METHOD_LABELS.get(m, m),
            color=METHOD_COLORS.get(m),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(per_deg_keys, rotation=20, ha="right")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Recall@1")
    ax1.set_title("Recall@1 by Degradation Type")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right: Severity alpha curve
    alphas = [float(a) for a in per_alpha_keys]
    for m in methods:
        vals = [eval_results["methods"][m]["per_alpha"][a]["recall@1"] for a in per_alpha_keys]
        ax2.plot(
            alphas,
            vals,
            marker="o",
            linewidth=2,
            label=METHOD_LABELS.get(m, m),
            color=METHOD_COLORS.get(m),
        )
    ax2.set_xlabel("Degradation Severity (α)")
    ax2.set_ylabel("Recall@1")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Recall@1 vs. Degradation Severity (Single Degradations)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_latent_count_sweep(
    eval_results: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Validation trade-off curve: degraded Recall@1 vs. clean No-Op preservation."""
    sweep = eval_results.get("val_sweep", [])
    ns = [s["num_suppressed"] for s in sweep]
    deg_r1 = [s["val_deg_recall@1"] for s in sweep]
    clean_cos = [s["val_clean_cosine"] for s in sweep]
    clean_r1 = [s["val_clean_recall@1"] for s in sweep]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ns, deg_r1, "o-", linewidth=2, color="#2ecc71", label="Val Degraded Recall@1")
    ax.plot(ns, clean_cos, "s--", linewidth=2, color="#3498db", label="Val Clean No-Op Cosine")
    ax.plot(ns, clean_r1, "^:", linewidth=2, color="#9b59b6", label="Val Clean No-Op Recall@1")
    ax.axvline(
        eval_results["best_num_suppressed_latents"],
        color="#e74c3c",
        linestyle=":",
        label=f"Selected N* = {eval_results['best_num_suppressed_latents']}",
    )
    ax.set_xlabel("Number of Suppressed SAE Latents (N)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Sweep: Degraded Recovery vs. Clean Preservation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_sample_degradations(
    image_path: str | Path,
    alpha: float = 0.75,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visual sanity-check grid showing one clean image under all synthetic degradations."""
    with Image.open(image_path) as img:
        clean = img.convert("RGB")

    variants = [
        ("clean", 0.0),
        ("haze", alpha),
        ("rain", alpha),
        ("low_light", alpha),
        ("blur", alpha),
        ("rain+low_light", alpha),
        ("haze+blur", alpha),
    ]

    fig, axes = plt.subplots(1, len(variants), figsize=(2.6 * len(variants), 3.0))
    for ax, (name, a) in zip(axes, variants):
        rng = np.random.default_rng(seed)
        rendered = apply_degradation(clean, name, a, rng=rng)
        ax.imshow(rendered)
        ax.set_title(f"{name}\n(α={a:.2f})" if a > 0 else "clean", fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig
