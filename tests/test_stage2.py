"""Unit tests for Stage 2: synthetic degradations and strict dataset splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DataConfig
from src.dataset import (
    DegradedImageDataset,
    build_split_specs,
    create_image_splits,
    discover_image_dir,
    list_image_paths,
)
from src.degradations import DEGRADATION_REGISTRY, apply_degradation


def _make_dummy_image(size: int = 128, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_degradations_noop_and_determinism() -> None:
    img = _make_dummy_image()
    base = np.asarray(img)

    for name in list(DEGRADATION_REGISTRY.keys()) + ["rain+low_light", "haze+blur"]:
        # alpha=0.0 must be an exact no-op
        noop = apply_degradation(img, name, alpha=0.0, rng=np.random.default_rng(1))
        assert np.array_equal(base, np.asarray(noop)), f"{name} alpha=0 was not a no-op"

        # Same seed must yield byte-identical output
        out1 = apply_degradation(img, name, alpha=0.6, rng=np.random.default_rng(123))
        out2 = apply_degradation(img, name, alpha=0.6, rng=np.random.default_rng(123))
        assert np.array_equal(np.asarray(out1), np.asarray(out2)), f"{name} not deterministic"

        # Non-zero alpha must actually modify the image
        assert not np.array_equal(base, np.asarray(out1)), f"{name} alpha=0.6 did not alter image"


def test_severity_monotonicity() -> None:
    img = _make_dummy_image(size=224, seed=7)
    base = np.asarray(img, dtype=np.float32)

    for name in DEGRADATION_REGISTRY:
        low = np.asarray(
            apply_degradation(img, name, alpha=0.2, rng=np.random.default_rng(42)),
            dtype=np.float32,
        )
        high = np.asarray(
            apply_degradation(img, name, alpha=0.9, rng=np.random.default_rng(42)),
            dtype=np.float32,
        )
        diff_low = float(np.mean(np.abs(low - base)))
        diff_high = float(np.mean(np.abs(high - base)))
        assert diff_high > diff_low, f"{name}: expected higher alpha to cause larger change"


def test_splits_and_dataset(tmp_path: Path) -> None:
    nested = tmp_path / "val2017"
    nested.mkdir()
    for i in range(20):
        _make_dummy_image(size=64, seed=i).save(nested / f"{i:06d}.jpg")

    assert discover_image_dir(tmp_path) == nested
    paths = list_image_paths(tmp_path)
    assert len(paths) == 20

    splits = create_image_splits(paths, n_train=10, n_val=4, n_test=6, seed=42)
    assert len(splits["train"]) == 10
    assert len(splits["val"]) == 4
    assert len(splits["test"]) == 6

    cfg = DataConfig(
        n_train=10,
        n_val=4,
        n_test=6,
        train_views_per_image=4,
        eval_alphas=(0.5, 1.0),
    )
    train_specs = build_split_specs("train", splits["train"], cfg, seed=42)
    val_specs = build_split_specs("val", splits["val"], cfg, seed=42)
    test_specs = build_split_specs("test", splits["test"], cfg, seed=42)

    # Train: 10 images * (1 clean + 4 single views) = 50; no compound
    assert len(train_specs) == 50
    assert all(not s.is_compound for s in train_specs)

    # Val: 4 images * (1 clean + 4 singles * 2 alphas) = 36; no compound
    assert len(val_specs) == 36
    assert all(not s.is_compound for s in val_specs)

    # Test: 6 images * (1 clean + 4 singles * 2 alphas + 2 compounds * 2 alphas) = 78
    assert len(test_specs) == 78
    assert any(s.is_compound for s in test_specs)

    ds = DegradedImageDataset(test_specs[:5])
    sample = ds[0]
    assert isinstance(sample["image"], Image.Image)
    assert sample["degradation"] == "clean"
    assert sample["alpha"] == 0.0
