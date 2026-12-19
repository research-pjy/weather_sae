"""Unit tests for Stage 3: feature extraction pipeline and .pt cache roundtrip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.backbones import FeatureSplit, extract_split_features
from src.config import DataConfig
from src.dataset import DegradedImageDataset, build_split_specs


class _DummyBackbone(nn.Module):
    def __init__(self, feature_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(3, feature_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        return self.proj(pooled)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def test_extract_and_cache_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    img_paths: list[Path] = []
    for i in range(4):
        arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        p = tmp_path / f"{i:06d}.jpg"
        Image.fromarray(arr).save(p)
        img_paths.append(p)

    cfg = DataConfig(n_train=2, n_val=1, n_test=1, eval_alphas=(0.5,))
    specs = build_split_specs("test", img_paths, cfg, seed=42)
    ds = DegradedImageDataset(specs, transform=_pil_to_tensor)

    backbone = _DummyBackbone(feature_dim=32)
    split = extract_split_features(
        backbone=backbone,
        dataset=ds,
        split_name="test",
        batch_size=8,
        num_workers=0,
        device="cpu",
        use_amp=False,
        metadata={"model_name": "dummy"},
        show_progress=False,
    )

    assert split.num_samples == len(specs)
    assert split.feature_dim == 32
    assert int(split.clean_mask().sum()) == 4
    assert int(split.is_compound.sum()) == 4 * len(cfg.compound_degradations)

    cache_file = tmp_path / "test_cache.pt"
    split.save(cache_file)
    reloaded = FeatureSplit.load(cache_file)

    assert torch.allclose(split.features, reloaded.features)
    assert torch.equal(split.image_idx, reloaded.image_idx)
    assert split.degradation == reloaded.degradation
    assert reloaded.metadata["model_name"] == "dummy"
