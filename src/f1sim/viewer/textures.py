"""Tiling textures made in code, so the project ships no image files."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIZE = 512
WINDOWS = 4  # windows along each side of the facade texture


def _noise(rng, sigma, shape=(SIZE, SIZE)) -> np.ndarray:
    """Seamless smooth noise with zero mean and unit spread."""
    n = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return (n - n.mean()) / n.std()


def _image(rgb) -> Image.Image:
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")


def asphalt() -> Image.Image:
    """Across the image is across the road; the two darker grooves are where tyres run."""
    rng = np.random.default_rng(1)
    across = np.linspace(0, 1, SIZE)
    groove = sum(np.exp(-(((across - c) / 0.09) ** 2)) for c in (0.36, 0.64))
    tone = 0.33 + 0.028 * _noise(rng, 0.7) + 0.012 * _noise(rng, 14) - 0.065 * groove[None, :]
    return _image(tone[..., None] * np.array([1.0, 1.0, 1.03]))


def paving() -> Image.Image:
    """Asphalt without grooves, for the pits; vertex colours make it lighter where there is concrete."""
    rng = np.random.default_rng(5)
    tone = 0.31 + 0.028 * _noise(rng, 0.7) + 0.014 * _noise(rng, 18)
    return _image(tone[..., None] * np.array([1.0, 1.0, 1.03]))


def ground() -> Image.Image:
    """Neutral mottling; the vertex colour decides whether it is grass or sand."""
    rng = np.random.default_rng(2)
    tone = 0.86 + 0.07 * _noise(rng, 1.0) + 0.05 * _noise(rng, 6) + 0.04 * _noise(rng, 30)
    return _image(np.repeat(tone[..., None], 3, axis=2))


def facade() -> Image.Image:
    rng = np.random.default_rng(3)
    cell = SIZE // WINDOWS
    rgb = np.full((SIZE, SIZE, 3), 0.86) + 0.015 * _noise(rng, 2)[..., None]
    for k in range(WINDOWS**2):
        top, side = (k // WINDOWS) * cell, (k % WINDOWS) * cell
        rows, columns = slice(top + 26, top + cell - 22), slice(side + 16, side + cell - 16)
        shade = np.linspace(1.35, 0.8, rows.stop - rows.start)[:, None, None]
        rgb[rows, columns] = np.array([0.30, 0.40, 0.50]) * rng.uniform(0.7, 1.3) * shade
        middle = side + cell // 2
        rgb[rows, middle - 2:middle + 2] = 0.75
    return _image(rgb)


@lru_cache(maxsize=4)  # 6 MB each
def sky(zenith, horizon, clouds: float) -> Image.Image:
    """Left to right wraps round the horizon; the top row is straight up."""
    rng = np.random.default_rng(4)
    shape = height, _ = 512, 2048
    up = np.linspace(1, 0, height)[:, None]  # 1 overhead, 0 at the horizon
    rgb = np.array(horizon) + (np.array(zenith) - np.array(horizon)) * up[..., None] ** 0.55
    layers = ((44, 1.0), (18, 0.55), (7, 0.28), (3, 0.14))
    puffs = sum(weight * _noise(rng, (size * 0.45, size * 1.8), shape) for size, weight in layers)
    cover = np.clip((puffs - (1.5 - 1.6 * clouds)) / 1.3, 0, 1) * np.clip((up - 0.03) / 0.12, 0, 1)
    shade = np.roll(cover, -10, axis=0)[..., None]  # thicker cloud above reads as a darker base
    white = 1.0 - 0.16 * shade * np.array([1.0, 0.9, 0.75])
    opacity = 0.92 * cover[..., None]
    return _image(rgb * (1 - opacity) + white * opacity)
