"""Turn a Track into coloured triangle meshes. Pure numpy, so it is testable without a window.

Output axes are the viewer's: (x, up, y).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .model import Track

ASPHALT = (0.20, 0.21, 0.23, 1.0)
WHITE = (0.93, 0.93, 0.93, 1.0)
RED = (0.80, 0.10, 0.10, 1.0)
BLACK = (0.05, 0.05, 0.05, 1.0)

LINE_WIDTH_M = 0.25
KERB_WIDTH_M = 1.2
KERB_CURVATURE = 1 / 150   # kerbs where the corner radius is below 150 m
KERB_BLOCK_M = 4.0
START_DEPTH_M = 2.0
START_SQUARES = 12
LINE_LIFT_M = 0.04         # paint sits just above the road to avoid flicker
GRASS_BANDS = ((0.25, 0.38, 0.20, 1.0), (0.33, 0.47, 0.26, 1.0))
VERGE_WIDTH_M, BAND_M = 14.0, 12.0
POST_EVERY_M, POST_OFFSET_M, POST_HEIGHT_M, POST_SIZE_M = 25.0, 2.5, 1.1, 0.25
BRIDGE_HEIGHT_M = 7.0
BRIDGE_RAMP_M = 250.0


@dataclass(frozen=True)
class MeshData:
    vertices: np.ndarray   # (V, 3)
    triangles: np.ndarray  # (T, 3)
    colors: np.ndarray     # (V, 4) RGBA 0..1


@lru_cache(maxsize=32)
def find_crossings(track: Track) -> tuple[tuple[float, float], ...]:
    """(s_first, s_second) wherever the centreline crosses itself."""
    p = track.centre
    d = np.roll(p, -1, axis=0) - p
    found = []
    for i in range(len(p) - 2):
        j = np.arange(i + 2, len(p) - (i == 0))
        rel = p[j] - p[i]
        den = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (rel[:, 0] * d[j, 1] - rel[:, 1] * d[j, 0]) / den
            u = (rel[:, 0] * d[i, 1] - rel[:, 1] * d[i, 0]) / den
        for k in np.flatnonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1)):
            found.append((float(track.s[i]), float(track.s[j[k]])))
    return tuple(found)


def visual_height(track: Track) -> np.ndarray:
    """Height per station for DRAWING only; the source data and the physics are flat.

    Where a circuit crosses itself, the later pass is lifted over the earlier one.
    """
    height = np.zeros(len(track.s))
    for _, upper in find_crossings(track):
        gap = np.abs((track.s - upper + track.length / 2) % track.length - track.length / 2)
        ramp = 0.5 * (1 + np.cos(np.pi * np.clip(gap / BRIDGE_RAMP_M, 0, 1)))
        height = np.maximum(height, BRIDGE_HEIGHT_M * ramp)
    return height


def edge_heights(track: Track, height=None, bank=None) -> tuple[np.ndarray, np.ndarray]:
    """(left, right) edge height per station. `bank` in rad, + = left edge higher."""
    h = visual_height(track) if height is None else height
    tilt = 0.0 if bank is None else np.tan(bank)
    return h + track.w_left * tilt, h - track.w_right * tilt


def build_track_meshes(track: Track, height=None, bank=None) -> dict[str, MeshData]:
    h_left, h_right = edge_heights(track, height, bank)
    n = track.normal
    left, right = track.left, track.right
    asphalt = np.tile(ASPHALT, (len(h_left), 1))
    white = np.tile(WHITE, (len(h_left), 1))
    lines = _merge([
        _strip(left, left - n * LINE_WIDTH_M, h_left + LINE_LIFT_M, white),
        _strip(right + n * LINE_WIDTH_M, right, h_right + LINE_LIFT_M, white),
    ])
    blocks = (track.s // KERB_BLOCK_M).astype(int) % 2 == 0
    kerb_colors = np.where(blocks[:, None], RED, WHITE)
    tight = np.abs(track.curvature) > KERB_CURVATURE
    kerbs = _merge([
        _blocks(left + n * KERB_WIDTH_M, left, h_left + LINE_LIFT_M, kerb_colors, tight),
        _blocks(right, right - n * KERB_WIDTH_M, h_right + LINE_LIFT_M, kerb_colors, tight),
    ])
    return {"road": _strip(left, right, (h_left, h_right), asphalt), "lines": lines,
            "kerbs": kerbs, "start": _start_line(track, (h_left[0] + h_right[0]) / 2 + 2 * LINE_LIFT_M)}


def build_roadside(track: Track, height=None) -> dict[str, MeshData]:
    """Striped grass and marker posts. Without them, speed is invisible from a camera that follows a car."""
    h = visual_height(track) if height is None else height
    n, flat = track.normal, np.zeros(len(h))
    bands = np.array(GRASS_BANDS)[(track.s // BAND_M).astype(int) % 2]
    verge = _merge([_strip(track.left + n * VERGE_WIDTH_M, track.left, flat, bands),
                    _strip(track.right, track.right - n * VERGE_WIDTH_M, flat, bands)])
    posts = []
    for k, s in enumerate(np.arange(0, track.length, POST_EVERY_M)):
        right, left = track.widths_at(s)
        for lateral in (left + POST_OFFSET_M, -right - POST_OFFSET_M):
            x, y, _ = track.pose_at(s, lateral)
            if not track.project(x, y).on_track:  # the spot may lie on a neighbouring piece of road
                posts.append(_post(x, float(np.interp(s, track.s, h)), y, RED if k % 4 == 0 else WHITE))
    return {"verge": verge, "posts": _merge(posts)}


def _post(x: float, base: float, z: float, colour) -> MeshData:
    r = POST_SIZE_M / 2
    ring = [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)]
    vertices = np.array([(a, base + up, b) for up in (0.0, POST_HEIGHT_M) for a, b in ring])
    sides = [t for i in range(4) for t in ((i, (i + 1) % 4, i + 4), ((i + 1) % 4, (i + 1) % 4 + 4, i + 4))]
    return MeshData(vertices, np.array(sides + [(4, 5, 6), (4, 6, 7)]), np.tile(colour, (8, 1)))


def _strip(left, right, height, colors, keep=None) -> MeshData:
    """Closed ribbon between two edges at one height, or (left, right). `keep` selects which stations' quads are drawn."""
    n = len(left)
    h_left, h_right = height if isinstance(height, tuple) else (height, height)
    to3d = lambda edge, h: np.column_stack([edge[:, 0], h, edge[:, 1]])
    i = np.arange(n) if keep is None else np.flatnonzero(keep)
    j = (i + 1) % n
    triangles = np.vstack([np.column_stack([i, j, i + n]), np.column_stack([j, j + n, i + n])])
    return MeshData(np.vstack([to3d(left, h_left), to3d(right, h_right)]), triangles, np.vstack([colors, colors]))


def _blocks(left, right, height, colors, keep) -> MeshData:
    """Like _strip, but each quad has its own four corners, so colours change sharply."""
    corners = [np.column_stack([e[:, 0], height, e[:, 1]]) for e in (left, right)]
    quads = np.stack([corners[0], np.roll(corners[0], -1, axis=0), np.roll(corners[1], -1, axis=0), corners[1]], axis=1)[keep]
    base = np.arange(len(quads))[:, None] * 4
    return MeshData(quads.reshape(-1, 3), np.vstack([base + [0, 1, 3], base + [1, 2, 3]]), np.repeat(colors[keep], 4, axis=0))


def _merge(parts: list[MeshData]) -> MeshData:
    offsets = np.cumsum([0] + [len(p.vertices) for p in parts[:-1]])
    return MeshData(np.vstack([p.vertices for p in parts]),
                    np.vstack([p.triangles + o for p, o in zip(parts, offsets)]),
                    np.vstack([p.colors for p in parts]))


def _start_line(track: Track, height: float) -> MeshData:
    """Two-row chequered band across the road, ending at s = 0."""
    right, left = track.w_right[0], track.w_left[0]
    lateral = np.linspace(left, -right, START_SQUARES + 1)
    verts, tris, cols = [], [], []
    for row in range(2):
        back = -START_DEPTH_M * (row + 1) / 2
        for k in range(START_SQUARES):
            base = len(verts)
            for along, side in [(back, k), (back + START_DEPTH_M / 2, k), (back, k + 1), (back + START_DEPTH_M / 2, k + 1)]:
                p = track.centre[0] + track.tangent[0] * along + track.normal[0] * lateral[side]
                verts.append((p[0], height, p[1]))
                cols.append(WHITE if (row + k) % 2 else BLACK)
            tris += [(base, base + 1, base + 2), (base + 1, base + 3, base + 2)]
    return MeshData(np.array(verts), np.array(tris), np.array(cols))
