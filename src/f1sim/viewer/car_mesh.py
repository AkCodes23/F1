"""A simple open-wheel car built from boxes and wheels. Axes: x right, y up, z forward."""
from __future__ import annotations

import numpy as np

from f1sim.track.mesh import MeshData, _merge

DARK, TYRE, RIM = (0.07, 0.07, 0.08), (0.04, 0.04, 0.04), (0.45, 0.45, 0.47)
LIGHT = np.array([0.35, 0.85, -0.40]) / np.linalg.norm([0.35, 0.85, -0.40])
WHEEL_SIDES = 18


def build_car_mesh(body, length: float = 5.6, width: float = 2.0) -> MeshData:
    """Unit-proportioned parts scaled to the car's real length and width."""
    L, W = length, width
    parts = [
        # centre (x, y, z), size at the rear face (w, h), size at the front face (w, h), depth
        _block((0, 0.10, -0.02 * L), (0.70 * W, 0.08), (0.45 * W, 0.08), 0.62 * L, DARK),       # floor
        _block((0, 0.38, 0.02 * L), (0.34 * W, 0.50), (0.30 * W, 0.40), 0.30 * L, body),        # tub
        _block((0, 0.32, 0.31 * L), (0.28 * W, 0.34), (0.11 * W, 0.14), 0.28 * L, body),        # nose
        _block((0.25 * W, 0.34, -0.10 * L), (0.14 * W, 0.28), (0.22 * W, 0.42), 0.30 * L, body),  # sidepods
        _block((-0.25 * W, 0.34, -0.10 * L), (0.14 * W, 0.28), (0.22 * W, 0.42), 0.30 * L, body),
        _block((0, 0.62, -0.20 * L), (0.06 * W, 0.22), (0.20 * W, 0.62), 0.30 * L, body),       # engine cover
        _block((0, 0.72, 0.05 * L), (0.22 * W, 0.05), (0.05 * W, 0.05), 0.15 * L, DARK),        # halo
        _block((0, 0.62, 0.02 * L), (0.14 * W, 0.24), (0.14 * W, 0.20), 0.05 * L, (0.95, 0.85, 0.2)),  # helmet
        _block((0, 0.12, 0.47 * L), (0.94 * W, 0.05), (0.94 * W, 0.03), 0.06 * L, body),        # front wing
        _block((0, 0.88, -0.46 * L), (0.52 * W, 0.06), (0.52 * W, 0.04), 0.07 * L, body),       # rear wing
        _block((0.26 * W, 0.64, -0.46 * L), (0.02, 0.56), (0.02, 0.56), 0.08 * L, DARK),
        _block((-0.26 * W, 0.64, -0.46 * L), (0.02, 0.56), (0.02, 0.56), 0.08 * L, DARK),
    ]
    for side in (-1, 1):
        for z, wide in ((0.33 * L, 0.32), (-0.31 * L, 0.38)):
            parts.append(_wheel(side * (W / 2 - wide / 2), z, radius=0.34, wide=wide))
    return _merge(parts)


def _shaded(corners: np.ndarray, colour) -> MeshData:
    """One flat polygon with its brightness baked in, since the scene has no lights."""
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    size = np.linalg.norm(normal)
    glow = 0.62 + 0.38 * max(0.0, float(normal @ LIGHT) / size) if size else 0.62
    rgba = np.append(np.clip(np.array(colour) * glow * 1.15, 0, 1), 1.0)
    fan = [(0, i, i + 1) for i in range(1, len(corners) - 1)]
    return MeshData(corners, np.array(fan), np.tile(rgba, (len(corners), 1)))


def _block(centre, rear, front, depth, colour) -> MeshData:
    """A box whose front and rear faces may differ in size."""
    c = np.array(centre, dtype=float)

    def face(size, z):
        w, h = size[0] / 2, size[1] / 2
        return [c + (sx * w, sy * h, z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    r, f = face(rear, -depth / 2), face(front, depth / 2)
    quads = [(f[0], f[1], f[2], f[3]), (r[1], r[0], r[3], r[2]), (r[0], f[0], f[3], r[3]),
             (f[1], r[1], r[2], f[2]), (r[3], f[3], f[2], r[2]), (r[0], r[1], f[1], f[0])]
    return _merge([_shaded(np.array(q), colour) for q in quads])


def _wheel(x, z, radius, wide) -> MeshData:
    a = np.linspace(0, 2 * np.pi, WHEEL_SIDES, endpoint=False)
    ring = np.column_stack([np.zeros_like(a), radius + radius * np.sin(a), z + radius * np.cos(a)])
    inner, outer = ring + (x - wide / 2, 0, 0), ring + (x + wide / 2, 0, 0)
    hub = np.array([0, radius, z])
    parts = [_shaded(np.array([inner[i], outer[i], outer[i - 1], inner[i - 1]]), TYRE) for i in range(WHEEL_SIDES)]
    for edge, out in ((inner[::-1], -1), (outer, 1)):
        parts.append(_shaded(edge, TYRE))
        middle = hub + (x + out * wide / 2, 0, 0)
        parts.append(_shaded(middle + (edge - middle) * 0.55 + (out * 0.004, 0, 0), RIM))
    return _merge(parts)
