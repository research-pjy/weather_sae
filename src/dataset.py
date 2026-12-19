"""Dataset discovery, strict image-ID splitting, and deterministic degraded views."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.config import DataConfig
from src.degradations import apply_degradation, format_degradation_name

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _deterministic_seed(*parts: Any) -> int:
    """Hash arbitrary metadata parts into a process-independent 32-bit seed."""
    joined = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(joined, digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def discover_image_dir(data_dir: str | Path) -> Path:
    """Locate the directory containing image files, handling common zip nesting."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    def _has_images(directory: Path) -> bool:
        return any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            for p in directory.iterdir()
        )

    if _has_images(root):
        return root

    for child in sorted(root.iterdir()):
        if child.is_dir() and _has_images(child):
            return child

    raise FileNotFoundError(
        f"No images with extensions {sorted(IMAGE_EXTENSIONS)} found in {root} "
        "or its immediate subdirectories."
    )


def list_image_paths(data_dir: str | Path) -> list[Path]:
    """Return deterministically sorted image file paths from ``data_dir``."""
    img_dir = discover_image_dir(data_dir)
    paths = [
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    paths.sort(key=lambda p: p.name)
    return paths


def create_image_splits(
    image_paths: list[Path],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
) -> dict[str, list[Path]]:
    """Create strict, disjoint image-ID splits (train / val / test)."""
    total_needed = n_train + n_val + n_test
    if total_needed > len(image_paths):
        raise ValueError(
            f"Requested {total_needed} images (train={n_train}, val={n_val}, "
            f"test={n_test}), but only {len(image_paths)} images were found."
        )

    # Sort by filename first so permutation is identical across operating systems
    sorted_paths = sorted(image_paths, key=lambda p: p.name)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_paths))
    shuffled = [sorted_paths[i] for i in perm]

    train_paths = shuffled[:n_train]
    val_paths = shuffled[n_train : n_train + n_val]
    test_paths = shuffled[n_train + n_val : total_needed]

    # Paranoid disjointness check
    train_set = {p.name for p in train_paths}
    val_set = {p.name for p in val_paths}
    test_set = {p.name for p in test_paths}
    assert train_set.isdisjoint(val_set), "Train/val split overlap detected."
    assert train_set.isdisjoint(test_set), "Train/test split overlap detected."
    assert val_set.isdisjoint(test_set), "Val/test split overlap detected."

    return {"train": train_paths, "val": val_paths, "test": test_paths}


@dataclass(frozen=True)
class SampleSpec:
    """Metadata specifying one deterministic clean or degraded image view."""

    split: str
    image_idx: int
    image_id: str
    image_path: Path
    degradation: str
    is_compound: bool
    alpha: float
    sample_seed: int


def build_split_specs(
    split_name: str,
    image_paths: list[Path],
    data_cfg: DataConfig,
    seed: int,
) -> list[SampleSpec]:
    """Generate the list of clean and degraded SampleSpecs for a dataset split.

    - ``train``: 1 clean view + ``train_views_per_image`` single-degradation views
      with continuous ``alpha ~ Uniform(train_alpha_min, train_alpha_max)``.
    - ``val``: 1 clean view + all single degradations across ``eval_alphas``.
    - ``test``: 1 clean view + all single degradations + held-out compound
      degradations across ``eval_alphas``.
    """
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split_name: {split_name!r}")

    specs: list[SampleSpec] = []
    singles = list(data_cfg.single_degradations)
    compounds = [format_degradation_name(c) for c in data_cfg.compound_degradations]

    for image_idx, path in enumerate(image_paths):
        image_id = path.stem

        # Always include the exact clean oracle view
        specs.append(
            SampleSpec(
                split=split_name,
                image_idx=image_idx,
                image_id=image_id,
                image_path=path,
                degradation="clean",
                is_compound=False,
                alpha=0.0,
                sample_seed=_deterministic_seed(seed, split_name, image_id, "clean", 0.0),
            )
        )

        if split_name == "train":
            view_rng = np.random.default_rng(
                _deterministic_seed(seed, "train_alphas", image_id)
            )
            # Cycle evenly through single degradations with a random starting offset
            offset = int(view_rng.integers(0, len(singles)))
            for v in range(data_cfg.train_views_per_image):
                deg = singles[(offset + v) % len(singles)]
                alpha = float(
                    view_rng.uniform(data_cfg.train_alpha_min, data_cfg.train_alpha_max)
                )
                specs.append(
                    SampleSpec(
                        split=split_name,
                        image_idx=image_idx,
                        image_id=image_id,
                        image_path=path,
                        degradation=deg,
                        is_compound=False,
                        alpha=alpha,
                        sample_seed=_deterministic_seed(
                            seed, split_name, image_id, deg, v, round(alpha, 6)
                        ),
                    )
                )
        else:
            for deg in singles:
                for alpha in data_cfg.eval_alphas:
                    specs.append(
                        SampleSpec(
                            split=split_name,
                            image_idx=image_idx,
                            image_id=image_id,
                            image_path=path,
                            degradation=deg,
                            is_compound=False,
                            alpha=float(alpha),
                            sample_seed=_deterministic_seed(
                                seed, split_name, image_id, deg, alpha
                            ),
                        )
                    )

            if split_name == "test":
                for deg in compounds:
                    for alpha in data_cfg.eval_alphas:
                        specs.append(
                            SampleSpec(
                                split=split_name,
                                image_idx=image_idx,
                                image_id=image_id,
                                image_path=path,
                                degradation=deg,
                                is_compound=True,
                                alpha=float(alpha),
                                sample_seed=_deterministic_seed(
                                    seed, split_name, image_id, deg, alpha
                                ),
                            )
                        )

    return specs


class DegradedImageDataset(Dataset):
    """PyTorch Dataset that applies deterministic synthetic degradations on the fly."""

    def __init__(
        self,
        specs: list[SampleSpec],
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.specs = specs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spec = self.specs[idx]
        with Image.open(spec.image_path) as img:
            rgb = img.convert("RGB")

        rng = np.random.default_rng(spec.sample_seed)
        degraded = apply_degradation(rgb, spec.degradation, spec.alpha, rng=rng)
        output_image = self.transform(degraded) if self.transform is not None else degraded

        return {
            "image": output_image,
            "image_idx": spec.image_idx,
            "image_id": spec.image_id,
            "degradation": spec.degradation,
            "is_compound": spec.is_compound,
            "alpha": spec.alpha,
        }
