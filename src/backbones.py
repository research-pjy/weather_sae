"""Frozen vision backbone wrappers and deterministic .pt feature caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import ExperimentConfig
from src.dataset import (
    DegradedImageDataset,
    build_split_specs,
    create_image_splits,
    list_image_paths,
)


@dataclass
class FeatureSplit:
    """Cached feature tensor and aligned per-sample metadata for one dataset split."""

    split: str
    features: torch.Tensor        # (N, D) float32
    image_idx: torch.Tensor       # (N,) int64
    image_id: list[str]           # length N
    degradation: list[str]        # length N
    is_compound: torch.Tensor     # (N,) bool
    alpha: torch.Tensor           # (N,) float32
    metadata: dict[str, Any]

    @property
    def num_samples(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    def clean_mask(self) -> torch.Tensor:
        return torch.tensor(
            [d == "clean" for d in self.degradation], dtype=torch.bool
        )

    def degradation_mask(self, name: str) -> torch.Tensor:
        return torch.tensor(
            [d == name for d in self.degradation], dtype=torch.bool
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "features": self.features.cpu(),
            "image_idx": self.image_idx.cpu(),
            "image_id": self.image_id,
            "degradation": self.degradation,
            "is_compound": self.is_compound.cpu(),
            "alpha": self.alpha.cpu(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeatureSplit":
        return cls(
            split=payload["split"],
            features=payload["features"].float(),
            image_idx=payload["image_idx"].long(),
            image_id=list(payload["image_id"]),
            degradation=list(payload["degradation"]),
            is_compound=payload["is_compound"].bool(),
            alpha=payload["alpha"].float(),
            metadata=dict(payload.get("metadata", {})),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically save the feature split to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        torch.save(self.to_dict(), tmp_path)
        tmp_path.replace(target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSplit":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls.from_dict(payload)


class FrozenTimmBackbone(nn.Module):
    """Frozen timm vision encoder returning pooled/[CLS] feature vectors."""

    def __init__(
        self,
        model_name: str,
        image_size: int = 224,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        import timm
        from timm.data import create_transform, resolve_model_data_config

        self.model_name = model_name
        self.image_size = image_size
        self.device = torch.device(device)

        try:
            self.model = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            )
        except TypeError:
            self.model = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
            )

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        data_cfg = resolve_model_data_config(self.model)
        data_cfg["input_size"] = (3, image_size, image_size)
        self.transform: Callable[[Image.Image], torch.Tensor] = create_transform(
            **data_cfg, is_training=False
        )
        self.feature_dim: int = int(getattr(self.model, "num_features", 0))

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.model(images)
        if feats.ndim > 2:
            feats = feats.mean(dim=1)
        return feats


def cache_path_for_split(cfg: ExperimentConfig, split_name: str) -> Path:
    """Canonical .pt cache file path for a given experiment and split."""
    safe_model = cfg.backbone.model_name.replace("/", "_").replace(".", "_")
    filename = f"{cfg.experiment_name}_{safe_model}_s{cfg.seed}_{split_name}.pt"
    return cfg.paths.cache_dir / filename


def extract_split_features(
    backbone: nn.Module,
    dataset: DegradedImageDataset,
    split_name: str,
    batch_size: int = 128,
    num_workers: int = 4,
    device: str = "cpu",
    use_amp: bool = True,
    metadata: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> FeatureSplit:
    """Run batched frozen-backbone inference over ``dataset`` and assemble a FeatureSplit."""
    dev = torch.device(device)
    use_cuda_amp = use_amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda_amp and torch.cuda.is_bf16_supported()) else torch.float16

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    all_features: list[torch.Tensor] = []
    all_image_idx: list[torch.Tensor] = []
    all_image_id: list[str] = []
    all_degradation: list[str] = []
    all_is_compound: list[torch.Tensor] = []
    all_alpha: list[torch.Tensor] = []

    iterator = tqdm(loader, desc=f"Extracting {split_name}", disable=not show_progress)
    backbone.eval()

    with torch.inference_mode():
        for batch in iterator:
            imgs = batch["image"].to(dev, non_blocking=True)
            if use_cuda_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    feats = backbone(imgs)
            else:
                feats = backbone(imgs)

            all_features.append(feats.float().cpu())
            all_image_idx.append(batch["image_idx"].long().cpu())
            all_image_id.extend(list(batch["image_id"]))
            all_degradation.extend(list(batch["degradation"]))
            all_is_compound.append(batch["is_compound"].bool().cpu())
            all_alpha.append(batch["alpha"].float().cpu())

    features = torch.cat(all_features, dim=0)
    image_idx = torch.cat(all_image_idx, dim=0)
    is_compound = torch.cat(all_is_compound, dim=0)
    alpha = torch.cat(all_alpha, dim=0)

    meta = dict(metadata or {})
    meta.update(
        {
            "split": split_name,
            "num_samples": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
        }
    )

    return FeatureSplit(
        split=split_name,
        features=features,
        image_idx=image_idx,
        image_id=all_image_id,
        degradation=all_degradation,
        is_compound=is_compound,
        alpha=alpha,
        metadata=meta,
    )


def extract_or_load_features(
    cfg: ExperimentConfig,
    force_recompute: bool = False,
    show_progress: bool = True,
) -> dict[str, FeatureSplit]:
    """Load cached train/val/test FeatureSplits if present, otherwise extract and cache them."""
    cfg.paths.ensure_dirs()
    split_names = ("train", "val", "test")
    cache_paths = {s: cache_path_for_split(cfg, s) for s in split_names}

    if not force_recompute and all(p.exists() for p in cache_paths.values()):
        loaded = {s: FeatureSplit.load(p) for s, p in cache_paths.items()}
        return loaded

    device = cfg.resolve_device()
    backbone = FrozenTimmBackbone(
        model_name=cfg.backbone.model_name,
        image_size=cfg.data.image_size,
        device=device,
    )

    image_paths = list_image_paths(cfg.paths.data_dir)
    splits = create_image_splits(
        image_paths=image_paths,
        n_train=cfg.data.n_train,
        n_val=cfg.data.n_val,
        n_test=cfg.data.n_test,
        seed=cfg.seed,
    )

    results: dict[str, FeatureSplit] = {}
    for split_name in split_names:
        cache_file = cache_paths[split_name]
        if not force_recompute and cache_file.exists():
            results[split_name] = FeatureSplit.load(cache_file)
            continue

        specs = build_split_specs(
            split_name=split_name,
            image_paths=splits[split_name],
            data_cfg=cfg.data,
            seed=cfg.seed,
        )
        dataset = DegradedImageDataset(specs=specs, transform=backbone.transform)
        feature_split = extract_split_features(
            backbone=backbone,
            dataset=dataset,
            split_name=split_name,
            batch_size=cfg.backbone.batch_size,
            num_workers=cfg.backbone.num_workers,
            device=device,
            use_amp=cfg.backbone.use_amp,
            metadata={
                "model_name": cfg.backbone.model_name,
                "image_size": cfg.data.image_size,
                "seed": cfg.seed,
                "smoke_test": cfg.smoke_test,
                "n_images": len(splits[split_name]),
            },
            show_progress=show_progress,
        )
        feature_split.save(cache_file)
        results[split_name] = feature_split

    return results
