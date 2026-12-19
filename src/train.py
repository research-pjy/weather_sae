"""SAE training loop on cached feature tensors with checkpointing and logging."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from src.backbones import FeatureSplit
from src.config import ExperimentConfig, SAEConfig, seed_everything
from src.sae import TopKSAE


def checkpoint_path_for_experiment(cfg: ExperimentConfig) -> Path:
    """Canonical best-checkpoint path for an experiment."""
    return cfg.paths.checkpoint_dir / f"{cfg.experiment_name}_sae_best.pt"


def save_sae_checkpoint(
    path: str | Path,
    model: TopKSAE,
    cfg: ExperimentConfig,
    epoch: int,
    best_val_mse: float,
    history: list[dict[str, float]],
) -> Path:
    """Atomically save SAE model weights, config, and training history."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "sae_config": asdict(model.cfg),
        "experiment_config": cfg.to_dict(),
        "epoch": epoch,
        "best_val_mse": best_val_mse,
        "history": history,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_sae_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[TopKSAE, dict[str, Any]]:
    """Reload a trained TopKSAE and its metadata from a checkpoint file."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    sae_cfg = SAEConfig(**payload["sae_config"])
    model = TopKSAE(input_dim=int(payload["input_dim"]), cfg=sae_cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload


@torch.inference_mode()
def evaluate_sae_reconstruction(
    model: TopKSAE,
    features: torch.Tensor,
    batch_size: int = 1024,
    device: str = "cpu",
) -> dict[str, float]:
    """Compute reconstruction MSE, explained variance (R^2), L0, and dead fraction."""
    model.eval()
    dev = torch.device(device)
    loader = DataLoader(TensorDataset(features), batch_size=batch_size, shuffle=False)

    total_sq_err = 0.0
    total_elements = 0
    l0_sum = 0.0
    n_samples = 0

    for (batch_x,) in loader:
        batch_x = batch_x.to(dev)
        out = model(batch_x)
        total_sq_err += float((out.x_hat - batch_x).pow(2).sum().item())
        total_elements += batch_x.numel()
        l0_sum += float(out.l0.item()) * batch_x.shape[0]
        n_samples += batch_x.shape[0]

    mse = total_sq_err / max(total_elements, 1)
    total_var = float(
        (features - features.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8).item()
    )
    r2 = 1.0 - (mse / total_var)
    dead_frac = float(
        (model.num_tokens_since_fired >= model.dead_token_threshold).float().mean().item()
    )

    return {
        "mse": mse,
        "r2": r2,
        "l0": l0_sum / max(n_samples, 1),
        "dead_frac": dead_frac,
    }


def train_sae(
    cfg: ExperimentConfig,
    train_split: FeatureSplit,
    val_split: FeatureSplit,
    resume_if_exists: bool = False,
    show_progress: bool = True,
) -> tuple[TopKSAE, list[dict[str, float]]]:
    """Train a TopKSAE on cached features and save the best checkpoint + history."""
    cfg.paths.ensure_dirs()
    ckpt_path = checkpoint_path_for_experiment(cfg)
    device = cfg.resolve_device()

    if resume_if_exists and ckpt_path.exists():
        model, payload = load_sae_checkpoint(ckpt_path, device=device)
        return model, list(payload.get("history", []))

    seed_everything(cfg.seed)
    dev = torch.device(device)

    train_features = train_split.features.float()
    val_features = val_split.features.float()

    model = TopKSAE(input_dim=train_split.feature_dim, cfg=cfg.sae).to(dev)
    model.init_from_data(train_features)

    train_loader = DataLoader(
        TensorDataset(train_features),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    total_steps = max(cfg.train.epochs * len(train_loader), 1)
    warmup_steps = min(cfg.train.warmup_steps, max(total_steps // 5, 1))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    history: list[dict[str, float]] = []
    best_val_mse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    epoch_iter = tqdm(
        range(1, cfg.train.epochs + 1),
        desc="Training TopKSAE",
        disable=not show_progress,
    )

    for epoch in epoch_iter:
        model.train()
        train_mse_sum = 0.0
        train_auxk_sum = 0.0
        train_r2_sum = 0.0
        train_n = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(dev)
            optimizer.zero_grad(set_to_none=True)

            out = model(batch_x)
            out.total_loss.backward()

            if cfg.sae.normalize_decoder:
                model.remove_parallel_decoder_grad()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)

            optimizer.step()
            if cfg.sae.normalize_decoder:
                model.normalize_decoder_weights()
            scheduler.step()

            bs = batch_x.shape[0]
            train_mse_sum += float(out.mse_loss.item()) * bs
            train_auxk_sum += float(out.auxk_loss.item()) * bs
            train_r2_sum += float(out.explained_variance.item()) * bs
            train_n += bs

        row: dict[str, float] = {
            "epoch": float(epoch),
            "lr": float(scheduler.get_last_lr()[0]),
            "train_mse": train_mse_sum / max(train_n, 1),
            "train_auxk": train_auxk_sum / max(train_n, 1),
            "train_r2": train_r2_sum / max(train_n, 1),
        }

        should_eval = (
            epoch == 1
            or epoch == cfg.train.epochs
            or (epoch % cfg.train.eval_every_epochs == 0)
        )
        if should_eval:
            val_metrics = evaluate_sae_reconstruction(
                model=model,
                features=val_features,
                batch_size=max(cfg.train.batch_size, 512),
                device=device,
            )
            row.update(
                {
                    "val_mse": val_metrics["mse"],
                    "val_r2": val_metrics["r2"],
                    "val_l0": val_metrics["l0"],
                    "val_dead_frac": val_metrics["dead_frac"],
                }
            )
            if val_metrics["mse"] < best_val_mse:
                best_val_mse = val_metrics["mse"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(row)
        if show_progress and "val_r2" in row:
            epoch_iter.set_postfix(
                train_mse=f"{row['train_mse']:.4f}",
                val_r2=f"{row['val_r2']:.3f}",
                dead=f"{row['val_dead_frac']:.1%}",
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    save_sae_checkpoint(
        path=ckpt_path,
        model=model,
        cfg=cfg,
        epoch=best_epoch,
        best_val_mse=best_val_mse,
        history=history,
    )

    history_path = cfg.paths.output_dir / f"{cfg.experiment_name}_train_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return model, history
