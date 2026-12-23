"""How much of the sky each point of a car sees, worked out once from its shape: what makes undercuts, wheel wells and the
cockpit dark. Pure numpy. The car is put into a grid of small cubes, and rays from every point are followed through it.
"""
from __future__ import annotations

import numpy as np

CELL_M = 0.035
RAYS, STEPS, REACH_M = 40, 13, 0.62
GROUND_OPEN = 0.45        # light that comes back from the road, as a share of the sky's
ROOM_CELLS = 4


def _filled(vertices: np.ndarray, triangles: np.ndarray, low: np.ndarray, shape) -> np.ndarray:
    """The cubes that the surface passes through."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    size = np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1))
    full = np.zeros(shape, dtype=bool)
    for finer in (2, 6, 18, 40):
        mine = (size / (CELL_M * 0.7) <= finer) & (size / (CELL_M * 0.7) > {2: -1, 6: 2, 18: 6, 40: 18}[finer]) | (finer == 40) & (size / (CELL_M * 0.7) > 40)
        if not mine.any():
            continue
        u, v = np.meshgrid(np.linspace(0, 1, finer + 1), np.linspace(0, 1, finer + 1))
        inside = u + v <= 1
        u, v = u[inside][:, None, None], v[inside][:, None, None]
        spots = (a[mine] + u * (b[mine] - a[mine]) + v * (c[mine] - a[mine])).reshape(-1, 3)
        full[tuple(((spots - low) / CELL_M).astype(int).T)] = True
    return full


def openness(vertices: np.ndarray, normals: np.ndarray, triangles: np.ndarray, at: np.ndarray, way: np.ndarray) -> np.ndarray:
    """0 shut in .. 1 free, at the points `at` that face `way`, near the solid of `vertices` and `triangles`."""
    low = vertices.min(axis=0) - ROOM_CELLS * CELL_M
    shape = np.ceil((vertices.max(axis=0) - low) / CELL_M).astype(int) + ROOM_CELLS
    full = _filled(vertices, triangles, low, shape)
    k = np.arange(RAYS) + 0.5                       # spread evenly over the sphere
    up, around = 1 - 2 * k / RAYS, np.pi * (1 + 5**0.5) * k
    rays = np.column_stack([np.sqrt(1 - up**2) * np.cos(around), up, np.sqrt(1 - up**2) * np.sin(around)])
    weight = np.maximum(way @ rays.T, 0.0)
    seen, start = np.where(rays[None, :, 1] < 0, GROUND_OPEN, 1.0) * np.ones((len(at), 1)), at + way * CELL_M * 1.6
    blocked = np.zeros((len(at), RAYS), dtype=bool)
    for step in np.linspace(0.3 * CELL_M, REACH_M, STEPS):
        spots = ((start[:, None] + rays[None] * step - low) / CELL_M).astype(int)
        inside = ((spots >= 0) & (spots < shape)).all(axis=2)
        spots = np.where(inside[..., None], spots, 0)
        blocked |= inside & full[spots[..., 0], spots[..., 1], spots[..., 2]]
    return ((~blocked) * seen * weight).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-9)


def footprint(vertices: np.ndarray, triangles: np.ndarray, size: tuple[int, int], reach: tuple[float, float], blur: float = 2.2) -> np.ndarray:
    """(rows, columns) 0..1: how dark the road is under a car that stands on it. Rows run from back to front, columns from
    left to right, over `reach` metres either way of its middle. The lower the car is, the darker."""
    from scipy.ndimage import gaussian_filter
    rows, columns = size
    dark = np.zeros(size)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    inside = u + v <= 1
    spots = (a + u[inside][:, None, None] * (b - a) + v[inside][:, None, None] * (c - a)).reshape(-1, 3)
    i = ((spots[:, 2] / reach[0] + 1) / 2 * rows).astype(int).clip(0, rows - 1)
    j = ((spots[:, 0] / reach[1] + 1) / 2 * columns).astype(int).clip(0, columns - 1)
    np.maximum.at(dark, (i, j), np.exp(-spots[:, 1] / 0.30))
    soft = 0.62 * gaussian_filter(dark, blur) + 0.38 * gaussian_filter(dark, 3.2 * blur)
    return np.clip(soft / 0.80, 0, 1)
