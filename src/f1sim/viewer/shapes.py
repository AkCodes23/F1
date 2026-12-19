"""Lit building blocks for scenery: boxes, turned solids and trees. Pure numpy."""
from __future__ import annotations

import numpy as np

from f1sim.track.mesh import MeshData

SUN = np.array([0.45, 0.78, -0.43])
EMPTY = MeshData(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 4)))

# (normal, four corners) in units of (half length, height, half depth)
_BOX_FACES = [((0, 0, 1), [(-1, 0, 1), (1, 0, 1), (1, 1, 1), (-1, 1, 1)]),
              ((0, 0, -1), [(1, 0, -1), (-1, 0, -1), (-1, 1, -1), (1, 1, -1)]),
              ((1, 0, 0), [(1, 0, 1), (1, 0, -1), (1, 1, -1), (1, 1, 1)]),
              ((-1, 0, 0), [(-1, 0, -1), (-1, 0, 1), (-1, 1, 1), (-1, 1, -1)]),
              ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)])]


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


def _light(normals) -> np.ndarray:
    return 0.60 + 0.45 * np.clip(normals @ SUN, 0, 1)


def faceted(triangles: np.ndarray, rgb: np.ndarray) -> MeshData:
    """(T, 3, 3) loose triangles, each lit as a flat facet."""
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    normal *= np.where(normal[:, 1:2] < -0.05, -1, 1)
    rgba = np.ones((len(triangles), 4))
    rgba[:, :3] = np.clip(rgb * _light(normal)[:, None], 0, 1)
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
    for normal, corners in _BOX_FACES:
        quad = np.zeros((n, 4, 3))
        for k, (l, h, d) in enumerate(corners):
            flat = along * (l * size[:, :1] / 2) + across * (d * size[:, 2:] / 2)
            quad[:, k] = centre + at(flat, h * size[:, 1])
        world = at(along * normal[0] + across * normal[2], normal[1])
        faces.append(quads(quad, rgb * _light(world)[:, None]))
    return merge(faces)


def _lathe(profile, sides: int) -> np.ndarray:
    """Loose triangles of a solid turned from (radius, height) pairs."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = lambda r, h: np.column_stack([r * np.cos(a), np.full(sides, h), r * np.sin(a)])
    triangles = []
    for (r0, h0), (r1, h1) in zip(profile, profile[1:]):
        low, high = ring(r0, h0), ring(r1, h1)
        for i in range(sides):
            j = (i + 1) % sides
            if r0 > 0:
                triangles.append((low[i], low[j], high[i]))
            if r1 > 0:
                triangles.append((low[j], high[j], high[i]))
    return np.array(triangles)


def _frond(a: float) -> np.ndarray:
    tip = lambda r, turn, h: (r * np.cos(a + turn), h, r * np.sin(a + turn))
    return np.array([[(0, 0.86, 0), tip(0.17, turn, 0.95), tip(0.36, 0, 0.76)] for turn in (-0.25, 0.25)])


_TRUNK, _WOOD = [(0.03, 0.0), (0.02, 0.45)], (0.32, 0.24, 0.17)
_CROWN = [(0.0, 0.26), (0.22, 0.36), (0.31, 0.56), (0.24, 0.80), (0.10, 0.95), (0.0, 1.0)]
TREES = {  # unit height: [(triangles, colour)]
    "conifer": [(_lathe(_TRUNK, 5), _WOOD)] + [(_lathe([(r, h), (0.0, h + d)], 7), (0.12, 0.27, 0.14))
                                               for r, h, d in ((0.20, 0.14, 0.42), (0.155, 0.36, 0.38), (0.105, 0.58, 0.42))],
    "broadleaf": [(_lathe(_TRUNK, 5), _WOOD), (_lathe(_CROWN, 8), (0.22, 0.38, 0.14))],
    "palm": [(_lathe([(0.028, 0.0), (0.018, 0.86)], 5), (0.46, 0.36, 0.25))]
            + [(_frond(a), (0.25, 0.42, 0.17)) for a in np.linspace(0, 2 * np.pi, 9, endpoint=False)],
}


def trees(kind: str, spots, height, turn, tint) -> MeshData:
    """One tree per ground position; `tint` (N, 3) multiplies its colours."""
    cos, sin = np.cos(turn)[:, None, None], np.sin(turn)[:, None, None]
    parts = []
    for template, rgb in TREES[kind]:
        t = template[None] * height[:, None, None, None]
        world = np.stack([t[..., 0] * cos - t[..., 2] * sin, t[..., 1], t[..., 0] * sin + t[..., 2] * cos], axis=-1)
        world = world + at(spots, 0)[:, None, None, :]
        parts.append(faceted(world.reshape(-1, 3, 3), np.repeat(np.array(rgb) * tint, len(template), axis=0)))
    return merge(parts)


def shadows(spots, height) -> MeshData:
    """Soft dark ovals on the ground, thrown away from the sun."""
    away = -SUN[[0, 2]] / np.linalg.norm(SUN[[0, 2]])
    sides = 10
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    oval = np.outer(np.cos(a) * 0.42, away) + np.outer(np.sin(a) * 0.24, [-away[1], away[0]])
    middle = spots + away * height[:, None] * 0.32
    points = np.concatenate([middle[:, None], middle[:, None] + oval[None] * height[:, None, None]], axis=1)
    base = np.arange(len(spots))[:, None] * (sides + 1)
    fan = [base + [0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)]
    rgba = np.zeros((len(spots), sides + 1, 4))
    rgba[:, 0, 3] = 0.55
    return MeshData(at(points.reshape(-1, 2), 0.0), np.vstack(fan), rgba.reshape(-1, 4))
