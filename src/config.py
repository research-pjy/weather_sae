"""Centralized configuration dataclasses and deterministic seeding utilities."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Tuple

import numpy as np


@dataclass
class PathsConfig:
    """Environment-agnostic filesystem paths for data, caches, checkpoints, and outputs."""

    data_dir: Path = Path("data/val2017")
    cache_dir: Path = Path("artifacts/cache")
    checkpoint_dir: Path = Path("artifacts/checkpoints")
    output_dir: Path = Path("artifacts/outputs")
    dataset_zip: Path | None = None

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.cache_dir = Path(self.cache_dir)
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.output_dir = Path(self.output_dir)
        if self.dataset_zip is not None:
            self.dataset_zip = Path(self.dataset_zip)

    def ensure_dirs(self) -> None:
        """Create artifact directories if they do not already exist."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_colab(
        cls,
        drive_project_dir: str | Path = "/content/drive/MyDrive/Projects/weather_sae",
        dataset_zip: str | Path = "/content/drive/MyDrive/Projects/datasets/coco_val2017.zip",
        local_data_dir: str | Path = "/content/data/val2017",
    ) -> "PathsConfig":
        """Construct standard Colab paths (local SSD for images, Drive for persistent artifacts)."""
        drive_root = Path(drive_project_dir)
        return cls(
            data_dir=Path(local_data_dir),
            cache_dir=drive_root / "cache",
            checkpoint_dir=drive_root / "checkpoints",
            output_dir=drive_root / "outputs",
            dataset_zip=Path(dataset_zip),
        )

    @classmethod
    def for_local(cls, root: str | Path = ".") -> "PathsConfig":
        """Construct local development / smoke-test paths."""
        base = Path(root)
        return cls(
            data_dir=base / "data" / "val2017",
            cache_dir=base / "artifacts" / "cache",
            checkpoint_dir=base / "artifacts" / "checkpoints",
            output_dir=base / "artifacts" / "outputs",
            dataset_zip=None,
        )


@dataclass
class DataConfig:
    """Dataset split sizes and synthetic degradation sampling parameters."""

    n_train: int = 3500
    n_val: int = 500
    n_test: int = 1000
    image_size: int = 224
    single_degradations: Tuple[str, ...] = ("haze", "rain", "low_light", "blur")
    compound_degradations: Tuple[Tuple[str, ...], ...] = (
        ("rain", "low_light"),
        ("haze", "blur"),
    )
    train_views_per_image: int = 8
    train_alpha_min: float = 0.15
    train_alpha_max: float = 1.0
    eval_alphas: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)


@dataclass
class BackboneConfig:
    """Frozen vision encoder and feature extraction configuration."""

    model_name: str = "vit_base_patch14_dinov2.lvd142m"
    feature_dim: int = 768
    batch_size: int = 128
    num_workers: int = 4
    use_amp: bool = True


@dataclass
class SAEConfig:
    """TopK Sparse Autoencoder hyperparameters."""

    expansion_factor: int = 8
    k: int = 32
    auxk_k: int = 64
    auxk_coef: float = 1.0 / 32.0
    dead_token_threshold: int = 10_000
    center_input: bool = True
    normalize_decoder: bool = True

    def hidden_dim(self, input_dim: int) -> int:
        return input_dim * self.expansion_factor


@dataclass
class TrainConfig:
    """SAE optimization and checkpointing settings."""

    epochs: int = 40
    batch_size: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    warmup_steps: int = 100
    eval_every_epochs: int = 5


@dataclass
class EvalConfig:
    """Degradation-latent discovery, editing, and baseline evaluation settings."""

    latent_counts_to_sweep: Tuple[int, ...] = (4, 8, 16, 32, 64)
    default_num_suppressed_latents: int = 16
    min_clean_selectivity_margin: float = 0.0
    linear_beta_grid: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.25)
    recall_ks: Tuple[int, ...] = (1, 5, 10)


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str = "track_a_dinov2_vitb14"
    seed: int = 42
    smoke_test: bool = False
    device: str = "auto"
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        if self.smoke_test:
            self._apply_smoke_test_overrides()

    def _apply_smoke_test_overrides(self) -> None:
        """Shrink dataset, SAE size, and epochs for fast end-to-end verification."""
        self.experiment_name = f"{self.experiment_name}_smoke"
        self.data.n_train = min(self.data.n_train, 64)
        self.data.n_val = min(self.data.n_val, 24)
        self.data.n_test = min(self.data.n_test, 32)
        self.data.train_views_per_image = min(self.data.train_views_per_image, 4)
        self.data.eval_alphas = (0.5, 1.0)
        self.backbone.batch_size = min(self.backbone.batch_size, 32)
        self.backbone.num_workers = 0
        self.sae.expansion_factor = min(self.sae.expansion_factor, 4)
        self.sae.k = min(self.sae.k, 16)
        self.sae.dead_token_threshold = 200
        self.train.epochs = min(self.train.epochs, 5)
        self.train.batch_size = min(self.train.batch_size, 64)
        self.train.eval_every_epochs = 1

    def resolve_device(self) -> str:
        """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary."""
        raw = asdict(self)

        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj

        return _convert(raw)

    def save_json(self, path: str | Path) -> Path:
        """Save configuration snapshot to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
