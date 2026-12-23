"""Building blocks for scenery: boxes, facets and tree shadows. Pure numpy. Light comes from the shader (world_shader.py)."""
from __future__ import annotations

import numpy as np

from f1sim.track.mesh import MeshData

EMPTY = MeshData(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 4)))

# Four corners of each face in units of (half length, height, half depth)
_BOX_FACES = [[(-1, 0, 1), (1, 0, 1), (1, 1, 1), (-1, 1, 1)], [(1, 0, -1), (-1, 0, -1), (-1, 1, -1), (1, 1, -1)],
              [(1, 0, 1), (1, 0, -1), (1, 1, -1), (1, 1, 1)], [(-1, 0, -1), (-1, 0, 1), (-1, 1, 1), (-1, 1, -1)],
              [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]]


def at(points, height) -> np.ndarray:
    """Ground positions (N, 2) lifted to viewer coordinates (x, up, y)."""
    return np.column_stack([points[:, 0], np.broadcast_to(height, len(points)), points[:, 1]])


def merge(parts: list[MeshData]) -> MeshData:
    if not parts:
        return EMPTY
    offsets = np.cumsum([0] + [len(p.vertices) for p in parts[:-1]])
    return MeshData(np.vstack([p.vertices for p in parts]),
                    np.vstack([p.triangles + o for p, o in zip(parts, offsets)]),
                    np.vstack([p.colors for p in parts]))


def quads(corners: np.ndarray, rgb) -> MeshData:
    """(N, 4, 3) corners in order round each quad; one colour for all, or one each."""
    n = len(corners)
    rgba = np.ones((n, 4))
    rgba[:, :3] = np.clip(rgb, 0, 1)
    base = np.arange(n)[:, None] * 4
    return MeshData(corners.reshape(-1, 3), np.vstack([base + [0, 1, 2], base + [0, 2, 3]]), np.repeat(rgba, 4, axis=0))


def faceted(triangles: np.ndarray, rgb: np.ndarray) -> MeshData:
    """(T, 3, 3) loose triangles, each with its own colour."""
    rgba = np.ones((len(triangles), 4))
    rgba[:, :3] = np.clip(rgb, 0, 1)
    return MeshData(triangles.reshape(-1, 3), np.arange(3 * len(triangles)).reshape(-1, 3), np.repeat(rgba, 3, axis=0))


def boxes(centre, along, size, rgb) -> MeshData:
    """Boxes standing on `centre` (N, 3), long side pointing `along` (N, 2); size = (long, high, deep).

    Vertices come face by face: the first 16 N belong to walls, the last 4 N to roofs.
    """
    parts = [np.atleast_2d(np.asarray(a, dtype=float)) for a in (centre, along, size, rgb)]
    n = max(len(a) for a in parts)
    centre, along, size, rgb = (np.broadcast_to(a, (n, a.shape[1])) for a in parts)
    across = np.column_stack([-along[:, 1], along[:, 0]])
    faces = []
    for corners in _BOX_FACES:
        quad = np.zeros((n, 4, 3))
        for k, (l, h, d) in enumerate(corners):
            flat = along * (l * size[:, :1] / 2) + across * (d * size[:, 2:] / 2)
            quad[:, k] = centre + at(flat, h * size[:, 1])
        faces.append(quads(quad, rgb))
    return merge(faces)


def shadows(spots, height, sun) -> MeshData:
    """Soft dark ovals on the ground, thrown away from the sun (x, up, y)."""
    away = -np.array([sun[0], sun[2]]) / max(np.hypot(sun[0], sun[2]), 1e-6)
    sides = 10
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    oval = np.outer(np.cos(a) * 0.42, away) + np.outer(np.sin(a) * 0.24, [-away[1], away[0]])
    middle = spots + away * height[:, None] * 0.6 * min(np.hypot(sun[0], sun[2]) / max(sun[1], 0.2), 2.5)
    points = np.concatenate([middle[:, None], middle[:, None] + oval[None] * height[:, None, None]], axis=1)
    base = np.arange(len(spots))[:, None] * (sides + 1)
    fan = [base + [0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)]
    rgba = np.zeros((len(spots), sides + 1, 4))
    rgba[:, 0, 3] = 0.55
    return MeshData(at(points.reshape(-1, 2), 0.0), np.vstack(fan), rgba.reshape(-1, 4))
