"""Parameterized synthetic weather and image degradation transforms.

All transforms operate on RGB PIL Images and accept a continuous severity
parameter ``alpha`` in ``[0.0, 1.0]`` plus an explicit ``np.random.Generator``
for deterministic reproducibility across local CPU and Colab GPU runs.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DegradationFn = Callable[[Image.Image, float, np.random.Generator], Image.Image]


def _validate_alpha(alpha: float) -> float:
    val = float(alpha)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"Severity alpha must be in [0.0, 1.0], got {alpha!r}.")
    return val


def _to_float_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _to_pil(arr: np.ndarray) -> Image.Image:
    clipped = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def apply_haze(
    image: Image.Image,
    alpha: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Atmospheric scattering haze with spatially varying transmission.

    Models ``I_haze(x, y) = I(x, y) * t(x, y) + A * (1 - t(x, y))`` where
    transmission ``t`` decreases with a smooth vertical depth proxy perturbed
    by low-frequency noise so haze is not merely a uniform global affine shift.
    """
    alpha = _validate_alpha(alpha)
    if alpha == 0.0:
        return image.convert("RGB").copy()

    arr = _to_float_array(image)
    h, w, _ = arr.shape

    # Smooth vertical depth gradient (farther near top, closer near bottom)
    y_grad = np.linspace(1.0, 0.45, h, dtype=np.float32)[:, None]
    depth = np.broadcast_to(y_grad, (h, w)).copy()

    # Low-frequency spatial perturbation resized smoothly to (h, w)
    grid_h, grid_w = 8, 8
    coarse = rng.uniform(0.75, 1.25, size=(grid_h, grid_w)).astype(np.float32)
    coarse_img = Image.fromarray((coarse * 127.5).astype(np.uint8), mode="L")
    smooth_noise = (
        np.asarray(coarse_img.resize((w, h), resample=Image.BILINEAR), dtype=np.float32)
        / 127.5
    )
    depth = np.clip(depth * smooth_noise, 0.2, 1.3)

    beta = 2.6 * alpha
    transmission = np.exp(-beta * depth)[..., None]

    # Atmospheric light with slight random cool/neutral tint
    base_airlight = float(rng.uniform(0.86, 0.96))
    tint = rng.uniform(-0.02, 0.02, size=(1, 1, 3)).astype(np.float32)
    airlight = np.clip(base_airlight + tint, 0.80, 0.99)

    hazed = arr * transmission + airlight * (1.0 - transmission)
    return _to_pil(hazed)


def apply_rain(
    image: Image.Image,
    alpha: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Oriented multi-scale rain streaks with subtle atmospheric rain veil."""
    alpha = _validate_alpha(alpha)
    if alpha == 0.0:
        return image.convert("RGB").copy()

    arr = _to_float_array(image)
    h, w, _ = arr.shape
    min_dim = min(h, w)
    scale = max(min_dim / 224.0, 0.5)

    # Consistent slant angle per image
    angle_deg = float(rng.uniform(-18.0, 18.0))
    angle_rad = math.radians(angle_deg)
    sin_a, cos_a = math.sin(angle_rad), math.cos(angle_rad)

    # Draw two scales of streaks on a grayscale canvas (count is resolution-invariant
    # because streak length and width already scale with min_dim)
    streak_canvas = Image.new("L", (w, h), color=0)
    draw = ImageDraw.Draw(streak_canvas)

    # Layer 1: fine background streaks
    n_fine = int(round(90 + 360 * alpha))
    fine_width = max(1, int(round(1.0 * scale)))
    for _ in range(n_fine):
        x0 = float(rng.uniform(-0.1 * w, 1.1 * w))
        y0 = float(rng.uniform(-0.1 * h, 1.1 * h))
        length = float(rng.uniform(0.04, 0.11) * min_dim)
        x1 = x0 + length * sin_a
        y1 = y0 + length * cos_a
        intensity = int(rng.uniform(90, 180) * (0.45 + 0.55 * alpha))
        draw.line([(x0, y0), (x1, y1)], fill=intensity, width=fine_width)

    # Layer 2: slightly longer/brighter foreground streaks
    n_coarse = int(round(20 + 80 * alpha))
    coarse_width = max(1, int(round(1.8 * scale)))
    for _ in range(n_coarse):
        x0 = float(rng.uniform(-0.1 * w, 1.1 * w))
        y0 = float(rng.uniform(-0.1 * h, 1.1 * h))
        length = float(rng.uniform(0.08, 0.18) * min_dim)
        x1 = x0 + length * sin_a
        y1 = y0 + length * cos_a
        intensity = int(rng.uniform(140, 235) * (0.5 + 0.5 * alpha))
        draw.line([(x0, y0), (x1, y1)], fill=intensity, width=coarse_width)

    # Soften streaks slightly so they blend naturally
    streak_canvas = streak_canvas.filter(ImageFilter.GaussianBlur(radius=0.6 * scale))
    streaks = (np.asarray(streak_canvas, dtype=np.float32) / 255.0)[..., None]

    # Mild atmospheric veil + slight darkening under rain clouds
    veil = 0.12 * alpha
    veil_color = np.array([[[0.78, 0.81, 0.85]]], dtype=np.float32)
    base = arr * (1.0 - veil) + veil_color * veil

    # Screen-like additive blend for bright rain streaks
    streak_strength = 0.65 * alpha + 0.15
    rainy = base + streaks * streak_strength * (1.0 - 0.5 * base)
    return _to_pil(rainy)


def apply_low_light(
    image: Image.Image,
    alpha: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Non-linear gamma darkening with mild heteroscedastic sensor noise."""
    alpha = _validate_alpha(alpha)
    if alpha == 0.0:
        return image.convert("RGB").copy()

    arr = _to_float_array(image)
    gamma = 1.0 + 3.0 * alpha
    gain = 1.0 - 0.35 * alpha
    dark = gain * np.power(np.clip(arr, 1e-6, 1.0), gamma)

    # Read + shot noise typical of low-light sensors
    read_sigma = 0.025 * alpha
    shot_sigma = 0.035 * alpha
    noise_std = np.sqrt(read_sigma**2 + (shot_sigma**2) * np.clip(dark, 0.0, 1.0))
    noise = rng.normal(0.0, 1.0, size=dark.shape).astype(np.float32) * noise_std

    return _to_pil(dark + noise)


def apply_blur(
    image: Image.Image,
    alpha: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Gaussian defocus blur with radius scaled by severity alpha."""
    alpha = _validate_alpha(alpha)
    if alpha == 0.0:
        return image.convert("RGB").copy()

    # Scale radius proportionally to image size (baseline calibrated at 224px)
    scale = min(image.size) / 224.0
    radius = (0.5 + 5.0 * alpha) * max(scale, 0.5)
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))


DEGRADATION_REGISTRY: dict[str, DegradationFn] = {
    "haze": apply_haze,
    "rain": apply_rain,
    "low_light": apply_low_light,
    "blur": apply_blur,
}


def format_degradation_name(degradation: str | Sequence[str]) -> str:
    """Canonical string name for single or compound degradations (e.g. 'rain+low_light')."""
    if isinstance(degradation, str):
        return degradation
    return "+".join(degradation)


def parse_degradation_components(degradation: str | Sequence[str]) -> tuple[str, ...]:
    """Split a degradation name or sequence into its atomic degradation components."""
    name = format_degradation_name(degradation).strip()
    if name == "clean":
        return ()
    parts = tuple(p.strip() for p in name.split("+") if p.strip())
    for part in parts:
        if part not in DEGRADATION_REGISTRY:
            raise ValueError(
                f"Unknown degradation component {part!r}. "
                f"Available: {sorted(DEGRADATION_REGISTRY.keys())}"
            )
    return parts


def apply_degradation(
    image: Image.Image,
    degradation: str | Sequence[str],
    alpha: float,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Apply a clean no-op, single degradation, or compound degradation sequentially."""
    alpha = _validate_alpha(alpha)
    components = parse_degradation_components(degradation)
    if not components or alpha == 0.0:
        return image.convert("RGB").copy()

    generator = rng if rng is not None else np.random.default_rng()
    out = image.convert("RGB")
    for comp in components:
        sub_seed = int(generator.integers(0, 2**32 - 1))
        out = DEGRADATION_REGISTRY[comp](out, alpha, np.random.default_rng(sub_seed))
    return out
