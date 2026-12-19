"""Degradation-latent discovery, surgical editing, retrieval metrics, controls, and baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.backbones import FeatureSplit
from src.config import ExperimentConfig
from src.degradations import parse_degradation_components
from src.sae import TopKSAE


@torch.inference_mode()
def encode_split(
    sae: TopKSAE,
    split: FeatureSplit,
    batch_size: int = 1024,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode all features in a FeatureSplit into sparse SAE latents on CPU."""
    sae.eval()
    dev = torch.device(device)
    loader = DataLoader(
        TensorDataset(split.features.float()),
        batch_size=batch_size,
        shuffle=False,
    )
    chunks: list[torch.Tensor] = []
    for (batch_x,) in loader:
        z = sae.encode(batch_x.to(dev))
        chunks.append(z.cpu())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def edit_split_features(
    sae: TopKSAE,
    features: torch.Tensor,
    suppress_indices: Sequence[int],
    scale: float = 0.0,
    batch_size: int = 1024,
    device: str = "cpu",
) -> torch.Tensor:
    """Apply residual-preserving SAE editing in batches and return edited features on CPU."""
    if len(suppress_indices) == 0:
        return features.float().clone()
    sae.eval()
    dev = torch.device(device)
    idx_tensor = torch.tensor(list(suppress_indices), dtype=torch.long, device=dev)
    loader = DataLoader(
        TensorDataset(features.float()),
        batch_size=batch_size,
        shuffle=False,
    )
    chunks: list[torch.Tensor] = []
    for (batch_x,) in loader:
        edited = sae.edit_features(batch_x.to(dev), suppress_indices=idx_tensor, scale=scale)
        chunks.append(edited.cpu())
    return torch.cat(chunks, dim=0)


def _pearson_corr_columns(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Vectorized Pearson correlation between each column of z (N, H) and target y (N,)."""
    z_f = z.float()
    y_f = y.float().unsqueeze(1)
    z_c = z_f - z_f.mean(dim=0, keepdim=True)
    y_c = y_f - y_f.mean(dim=0, keepdim=True)
    num = (z_c * y_c).sum(dim=0)
    den = torch.sqrt((z_c.pow(2).sum(dim=0) * y_c.pow(2).sum(dim=0)).clamp(min=1e-12))
    return num / den


def discover_degradation_latents(
    sae: TopKSAE,
    val_split: FeatureSplit,
    single_degradations: Sequence[str],
    device: str = "cpu",
) -> dict[str, Any]:
    """Identify degradation-selective SAE latents strictly on the validation split.

    For each single degradation ``d`` and each latent ``j``, computes:
      - ``corr_alpha[d, j]``: Pearson correlation with severity alpha (clean + d).
      - ``effect_size[d, j]``: standardized mean excess over clean images.
      - ``score[d, j]``: ``max(corr_alpha, 0) * max(effect_size, 0)``.
      - ``fire_rate_clean[j]`` and ``fire_rate_deg[d, j]``.
      - ``mean_clean[j]`` and ``mean_deg[d, j]``.
    """
    z_val = encode_split(sae, val_split, device=device)
    clean_mask = val_split.clean_mask()
    z_clean = z_val[clean_mask]

    mean_clean = z_clean.mean(dim=0)
    std_clean = z_clean.std(dim=0)
    fire_rate_clean = (z_clean > 0).float().mean(dim=0)

    per_deg: dict[str, dict[str, np.ndarray]] = {}
    score_matrix_rows: list[np.ndarray] = []
    corr_matrix_rows: list[np.ndarray] = []
    fire_matrix_rows: list[np.ndarray] = []

    for deg in single_degradations:
        deg_mask = val_split.degradation_mask(deg)
        if not bool(deg_mask.any()):
            continue
        z_deg = z_val[deg_mask]
        mean_deg = z_deg.mean(dim=0)
        std_deg = z_deg.std(dim=0)
        fire_rate_deg = (z_deg > 0).float().mean(dim=0)

        # Correlation with severity alpha across clean (alpha=0) + this degradation
        pair_mask = clean_mask | deg_mask
        corr_alpha = _pearson_corr_columns(z_val[pair_mask], val_split.alpha[pair_mask])

        effect_size = (mean_deg - mean_clean) / (std_clean + std_deg + 1e-4)
        score = torch.clamp(corr_alpha, min=0.0) * torch.clamp(effect_size, min=0.0)

        per_deg[deg] = {
            "score": score.numpy(),
            "corr_alpha": corr_alpha.numpy(),
            "effect_size": effect_size.numpy(),
            "mean_deg": mean_deg.numpy(),
            "fire_rate_deg": fire_rate_deg.numpy(),
        }
        score_matrix_rows.append(score.numpy())
        corr_matrix_rows.append(corr_alpha.numpy())
        fire_matrix_rows.append(fire_rate_deg.numpy())

    deg_names = list(per_deg.keys())
    return {
        "degradation_names": deg_names,
        "num_latents": int(z_val.shape[1]),
        "mean_clean": mean_clean.numpy(),
        "std_clean": std_clean.numpy(),
        "fire_rate_clean": fire_rate_clean.numpy(),
        "score_matrix": np.stack(score_matrix_rows, axis=0),  # (D_deg, H)
        "corr_matrix": np.stack(corr_matrix_rows, axis=0),    # (D_deg, H)
        "fire_matrix": np.stack(fire_matrix_rows, axis=0),    # (D_deg, H)
        "per_degradation": per_deg,
    }


def select_blind_suppression_latents(
    discovery: dict[str, Any],
    total_latents: int,
) -> list[int]:
    """Select a balanced set of top degradation-selective latents across all single degradations."""
    score_matrix: np.ndarray = discovery["score_matrix"]  # (D_deg, H)
    n_degs, n_latents = score_matrix.shape
    target = min(int(total_latents), n_latents)
    if target <= 0:
        return []

    selected: list[int] = []
    seen: set[int] = set()

    # Round-robin top ranked latents from each degradation so every weather type is represented
    ranked_per_deg = [np.argsort(-score_matrix[d]) for d in range(n_degs)]
    pointers = [0] * n_degs

    while len(selected) < target:
        progressed = False
        for d in range(n_degs):
            if len(selected) >= target:
                break
            while pointers[d] < n_latents:
                cand = int(ranked_per_deg[d][pointers[d]])
                pointers[d] += 1
                if cand not in seen and score_matrix[d, cand] > 0.0:
                    seen.add(cand)
                    selected.append(cand)
                    progressed = True
                    break
        if not progressed:
            break

    # Fallback top-up by max score across degradations if fewer than target had positive score
    if len(selected) < target:
        max_scores = score_matrix.max(axis=0)
        for cand in np.argsort(-max_scores):
            c = int(cand)
            if c not in seen:
                seen.add(c)
                selected.append(c)
            if len(selected) >= target:
                break

    return selected


def compute_retrieval_metrics(
    query_features: torch.Tensor,
    query_image_idx: torch.Tensor,
    gallery_features: torch.Tensor,
    gallery_image_idx: torch.Tensor,
    recall_ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Compute Recall@K, MRR, cosine similarity to clean twin, and MSE to clean twin."""
    q = query_features.float()
    g = gallery_features.float()
    q_idx = query_image_idx.long()
    g_idx = gallery_image_idx.long()

    # Map image_idx -> position in gallery
    gallery_pos = {int(idx.item()): pos for pos, idx in enumerate(g_idx)}
    gt_gallery_positions = torch.tensor(
        [gallery_pos[int(idx.item())] for idx in q_idx], dtype=torch.long
    )

    q_norm = F.normalize(q, p=2, dim=-1)
    g_norm = F.normalize(g, p=2, dim=-1)
    sim_matrix = q_norm @ g_norm.t()  # (N_q, N_g)

    # Exact paired clean-twin metrics
    paired_clean = g[gt_gallery_positions]
    cosine_to_clean = float(
        (q_norm * g_norm[gt_gallery_positions]).sum(dim=-1).mean().item()
    )
    mse_to_clean = float(F.mse_loss(q, paired_clean).item())

    # Rank of ground-truth clean twin (0-indexed: 0 means top-1)
    gt_scores = sim_matrix[torch.arange(sim_matrix.shape[0]), gt_gallery_positions]
    # Strict '>' counts how many gallery items beat the true twin
    ranks = (sim_matrix > gt_scores.unsqueeze(1)).sum(dim=1)  # (N_q,)

    metrics: dict[str, float] = {
        "n_queries": float(q.shape[0]),
        "cosine_to_clean": cosine_to_clean,
        "mse_to_clean": mse_to_clean,
        "mrr": float((1.0 / (ranks.float() + 1.0)).mean().item()),
    }
    for k in recall_ks:
        metrics[f"recall@{k}"] = float((ranks < k).float().mean().item())
    return metrics


def fit_linear_steering_baselines(
    val_split: FeatureSplit,
    single_degradations: Sequence[str],
    beta_grid: Sequence[float],
    recall_ks: Sequence[int] = (1, 5, 10),
) -> dict[str, Any]:
    """Fit both Blind Global and Oracle Per-Degradation linear steering on val_split."""
    clean_mask = val_split.clean_mask()
    deg_mask = ~clean_mask

    h_clean = val_split.features[clean_mask].float()
    idx_clean = val_split.image_idx[clean_mask]
    mean_clean = h_clean.mean(dim=0)

    # 1. Blind global mean-difference vector
    h_all_deg = val_split.features[deg_mask].float()
    idx_all_deg = val_split.image_idx[deg_mask]
    v_global = h_all_deg.mean(dim=0) - mean_clean

    best_global_beta = 1.0
    best_global_key = (-1.0, -1.0)
    for beta in beta_grid:
        edited = h_all_deg - float(beta) * v_global.unsqueeze(0)
        m = compute_retrieval_metrics(edited, idx_all_deg, h_clean, idx_clean, recall_ks)
        key = (m["recall@1"], m["cosine_to_clean"])
        if key > best_global_key:
            best_global_key = key
            best_global_beta = float(beta)

    # 2. Oracle per-degradation mean-difference vectors + best beta per degradation
    per_deg_vectors: dict[str, torch.Tensor] = {}
    per_deg_betas: dict[str, float] = {}

    for deg in single_degradations:
        m_deg = val_split.degradation_mask(deg)
        if not bool(m_deg.any()):
            continue
        h_d = val_split.features[m_deg].float()
        idx_d = val_split.image_idx[m_deg]
        v_d = h_d.mean(dim=0) - mean_clean
        per_deg_vectors[deg] = v_d

        best_b = 1.0
        best_key = (-1.0, -1.0)
        for beta in beta_grid:
            edited = h_d - float(beta) * v_d.unsqueeze(0)
            metrics = compute_retrieval_metrics(edited, idx_d, h_clean, idx_clean, recall_ks)
            key = (metrics["recall@1"], metrics["cosine_to_clean"])
            if key > best_key:
                best_key = key
                best_b = float(beta)
        per_deg_betas[deg] = best_b

    return {
        "v_global": v_global,
        "best_global_beta": best_global_beta,
        "per_deg_vectors": per_deg_vectors,
        "per_deg_betas": per_deg_betas,
    }


def apply_linear_blind(
    features: torch.Tensor,
    linear_state: dict[str, Any],
) -> torch.Tensor:
    """Apply blind global linear steering: h - beta * v_global."""
    v = linear_state["v_global"].to(features.device, dtype=features.dtype)
    beta = float(linear_state["best_global_beta"])
    return features - beta * v.unsqueeze(0)


def apply_linear_oracle(
    features: torch.Tensor,
    degradations: Sequence[str],
    linear_state: dict[str, Any],
) -> torch.Tensor:
    """Apply oracle per-degradation linear steering using ground-truth degradation labels."""
    edited = features.float().clone()
    per_deg_vectors: dict[str, torch.Tensor] = linear_state["per_deg_vectors"]
    per_deg_betas: dict[str, float] = linear_state["per_deg_betas"]

    for i, deg_name in enumerate(degradations):
        if deg_name == "clean":
            continue
        for comp in parse_degradation_components(deg_name):
            if comp in per_deg_vectors:
                edited[i] -= per_deg_betas[comp] * per_deg_vectors[comp]
    return edited


def _evaluate_method_on_split(
    edited_features: torch.Tensor,
    split: FeatureSplit,
    recall_ks: Sequence[int],
) -> dict[str, Any]:
    """Evaluate a method's edited features across singles, compounds, per-deg, per-alpha, and Clean No-Op."""
    clean_mask = split.clean_mask()
    gallery_clean = split.features[clean_mask].float()
    gallery_idx = split.image_idx[clean_mask]

    single_mask = (~clean_mask) & (~split.is_compound)
    compound_mask = (~clean_mask) & split.is_compound

    out: dict[str, Any] = {}

    # 1. Aggregate single degradations (blind multi-weather)
    if bool(single_mask.any()):
        out["single_overall"] = compute_retrieval_metrics(
            edited_features[single_mask],
            split.image_idx[single_mask],
            gallery_clean,
            gallery_idx,
            recall_ks,
        )

    # 2. Aggregate held-out compound degradations
    if bool(compound_mask.any()):
        out["compound_overall"] = compute_retrieval_metrics(
            edited_features[compound_mask],
            split.image_idx[compound_mask],
            gallery_clean,
            gallery_idx,
            recall_ks,
        )

    # 3. Clean No-Op Control (compare edited clean features against original clean gallery)
    out["clean_noop"] = compute_retrieval_metrics(
        edited_features[clean_mask],
        split.image_idx[clean_mask],
        gallery_clean,
        gallery_idx,
        recall_ks,
    )

    # 4. Per degradation type
    per_deg: dict[str, dict[str, float]] = {}
    unique_degs = sorted({d for d in split.degradation if d != "clean"})
    for deg in unique_degs:
        m = split.degradation_mask(deg)
        if bool(m.any()):
            per_deg[deg] = compute_retrieval_metrics(
                edited_features[m],
                split.image_idx[m],
                gallery_clean,
                gallery_idx,
                recall_ks,
            )
    out["per_degradation"] = per_deg

    # 5. Per severity alpha (across single degradations)
    per_alpha: dict[str, dict[str, float]] = {}
    if bool(single_mask.any()):
        unique_alphas = sorted({round(float(a), 4) for a in split.alpha[single_mask].tolist()})
        for alpha_val in unique_alphas:
            m = single_mask & (torch.abs(split.alpha - alpha_val) < 1e-3)
            if bool(m.any()):
                per_alpha[f"{alpha_val:.2f}"] = compute_retrieval_metrics(
                    edited_features[m],
                    split.image_idx[m],
                    gallery_clean,
                    gallery_idx,
                    recall_ks,
                )
    out["per_alpha"] = per_alpha

    return out


def run_full_evaluation(
    cfg: ExperimentConfig,
    sae: TopKSAE,
    val_split: FeatureSplit,
    test_split: FeatureSplit,
) -> dict[str, Any]:
    """Run validation-based discovery & tuning, then full test evaluation and baseline comparisons."""
    cfg.paths.ensure_dirs()
    device = cfg.resolve_device()
    singles = cfg.data.single_degradations
    recall_ks = cfg.eval.recall_ks

    # 1. Discover degradation-selective latents strictly on val_split
    discovery = discover_degradation_latents(
        sae=sae,
        val_split=val_split,
        single_degradations=singles,
        device=device,
    )

    # 2. Sweep number of suppressed latents on val_split to pick best N*
    val_clean_mask = val_split.clean_mask()
    val_deg_mask = ~val_clean_mask
    val_gallery = val_split.features[val_clean_mask].float()
    val_gallery_idx = val_split.image_idx[val_clean_mask]

    sweep_results: list[dict[str, Any]] = []
    best_n = cfg.eval.default_num_suppressed_latents
    best_val_key = (-1.0, -1.0)

    for n_latents in cfg.eval.latent_counts_to_sweep:
        latents = select_blind_suppression_latents(discovery, total_latents=n_latents)
        edited_val = edit_split_features(sae, val_split.features, latents, device=device)

        deg_m = compute_retrieval_metrics(
            edited_val[val_deg_mask],
            val_split.image_idx[val_deg_mask],
            val_gallery,
            val_gallery_idx,
            recall_ks,
        )
        clean_m = compute_retrieval_metrics(
            edited_val[val_clean_mask],
            val_split.image_idx[val_clean_mask],
            val_gallery,
            val_gallery_idx,
            recall_ks,
        )
        sweep_results.append(
            {
                "num_suppressed": int(n_latents),
                "latent_indices": latents,
                "val_deg_recall@1": deg_m["recall@1"],
                "val_deg_cosine": deg_m["cosine_to_clean"],
                "val_clean_recall@1": clean_m["recall@1"],
                "val_clean_cosine": clean_m["cosine_to_clean"],
            }
        )
        key = (deg_m["recall@1"], deg_m["cosine_to_clean"])
        if key > best_val_key:
            best_val_key = key
            best_n = int(n_latents)

    selected_latents = select_blind_suppression_latents(discovery, total_latents=best_n)

    # 3. Fit linear steering baselines strictly on val_split
    linear_state = fit_linear_steering_baselines(
        val_split=val_split,
        single_degradations=singles,
        beta_grid=cfg.eval.linear_beta_grid,
        recall_ks=recall_ks,
    )

    # 4. Evaluate all 4 methods on held-out test_split
    test_unedited = test_split.features.float()
    test_sae_blind = edit_split_features(sae, test_unedited, selected_latents, device=device)
    test_linear_blind = apply_linear_blind(test_unedited, linear_state)
    test_linear_oracle = apply_linear_oracle(test_unedited, test_split.degradation, linear_state)

    methods_eval = {
        "unedited": _evaluate_method_on_split(test_unedited, test_split, recall_ks),
        "sae_blind": _evaluate_method_on_split(test_sae_blind, test_split, recall_ks),
        "linear_blind": _evaluate_method_on_split(test_linear_blind, test_split, recall_ks),
        "linear_oracle": _evaluate_method_on_split(test_linear_oracle, test_split, recall_ks),
    }

    # Build compact top-latent diagnostics for JSON serialization & plotting
    top_latent_diagnostics: list[dict[str, Any]] = []
    deg_names = discovery["degradation_names"]
    for idx in selected_latents:
        row: dict[str, Any] = {
            "latent_idx": int(idx),
            "fire_rate_clean": float(discovery["fire_rate_clean"][idx]),
            "mean_clean": float(discovery["mean_clean"][idx]),
        }
        for d_i, d_name in enumerate(deg_names):
            row[f"corr_{d_name}"] = float(discovery["corr_matrix"][d_i, idx])
            row[f"fire_{d_name}"] = float(discovery["fire_matrix"][d_i, idx])
            row[f"score_{d_name}"] = float(discovery["score_matrix"][d_i, idx])
        top_latent_diagnostics.append(row)

    results: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "best_num_suppressed_latents": best_n,
        "selected_latents": selected_latents,
        "val_sweep": sweep_results,
        "linear_tuning": {
            "best_global_beta": linear_state["best_global_beta"],
            "per_deg_betas": linear_state["per_deg_betas"],
        },
        "top_latent_diagnostics": top_latent_diagnostics,
        "methods": methods_eval,
    }

    # Persist JSON & summary CSV
    json_path = cfg.paths.output_dir / f"{cfg.experiment_name}_eval_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    summary_rows: list[dict[str, Any]] = []
    for method_name, m_data in methods_eval.items():
        for bucket in ("single_overall", "compound_overall", "clean_noop"):
            if bucket in m_data:
                entry = {"method": method_name, "split_bucket": bucket}
                entry.update(m_data[bucket])
                summary_rows.append(entry)

    csv_path = cfg.paths.output_dir / f"{cfg.experiment_name}_eval_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    return results
