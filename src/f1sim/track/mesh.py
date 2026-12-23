"""Turn a Track into coloured triangle meshes. Pure numpy, so it is testable without a window.

Output axes are the viewer's: (x, up, y).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .model import Track

ASPHALT = (0.20, 0.21, 0.23, 1.0)
RUBBER = (0.12, 0.12, 0.13, 1.0)
DRS_GREEN = (0.10, 0.78, 0.30, 1.0)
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
GROOVE_LIFT_M = 0.02       # rubber sits above asphalt, below white paint lines
GROOVE_BASE_W, GROOVE_MAX_W, GROOVE_CURVATURE = 1.6, 2.8, 1 / 90
GROOVE_LOOKAHEAD_M, GROOVE_SHIFT_M, GROOVE_MARGIN_M = 60.0, 1.4, 0.4
GRID_FRONT_M, GRID_SIDE_M, GRID_WIDTH_M, GRID_LINE_M = 2.9, 4.5, 2.4, 0.18
DRS_BAND_M, DRS_BORDER_M = 0.5, 0.2
BRAKE_CURVATURE, BRAKE_APPROACH_CURVATURE = 1 / 90, 1 / 180
BRAKE_APPROACH_M, BRAKE_MIN_GAP_M = (30.0, 80.0), 200.0
BRAKE_DISTANCES_M = (150.0, 100.0, 50.0)
BRAKE_BOARD_W, BRAKE_BOARD_H, BRAKE_BOARD_BOTTOM_M = 1.2, 0.8, 0.5
BRAKE_BOARD_OFFSET_M, BRAKE_POST_SIZE_M = 2.0, 0.08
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
    return {"road": _strip(left, right, (h_left, h_right), asphalt), "lines": lines,
            "kerbs": _kerbs(track, h_left, h_right), "start": _start_line(track, (h_left[0] + h_right[0]) / 2 + 2 * LINE_LIFT_M)}


def _kerbs(track: Track, h_left, h_right) -> MeshData:
    """Those of data/runoff/kerbs.json, the same as the wheels feel; on other layouts flat ones where a bend is sharp."""
    from .kerb_mesh import kerb_quads
    from .kerbs import load_kerbs

    known = load_kerbs(track)
    if known is not None:
        quads, colours = kerb_quads(track, known, (h_left, h_right), LINE_LIFT_M)
        base = np.arange(len(quads))[:, None] * 4
        return MeshData(quads.reshape(-1, 3), np.vstack([base + [0, 1, 3], base + [1, 2, 3]]), np.repeat(colours, 4, axis=0))
    n, blocks = track.normal, (track.s // KERB_BLOCK_M).astype(int) % 2 == 0
    colours, tight = np.where(blocks[:, None], RED, WHITE), np.abs(track.curvature) > KERB_CURVATURE
    return _merge([
        _blocks(track.left + n * KERB_WIDTH_M, track.left, h_left + LINE_LIFT_M, colours, tight),
        _blocks(track.right, track.right - n * KERB_WIDTH_M, h_right + LINE_LIFT_M, colours, tight),
    ])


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


def build_grid_boxes(track: Track, height=None, bank=None, cars: int = 16) -> MeshData:
    """White F1 starting grid U-brackets at every slot of starting_grid(track, cars)."""
    from f1sim.race.grid import starting_grid

    base_h = visual_height(track) if height is None else height
    grid = starting_grid(track, cars)
    half_w, w = GRID_WIDTH_M / 2, GRID_LINE_M
    lift = 2 * LINE_LIFT_M
    parts = []
    for s, lat in zip(grid.s, grid.lateral):
        front, back = s + GRID_FRONT_M, s + GRID_FRONT_M - GRID_SIDE_M
        parts += [
            _road_quad(track, front - w, front, lat + half_w, lat - half_w, base_h, bank, lift, WHITE),
            _road_quad(track, back, front, lat + half_w, lat + half_w - w, base_h, bank, lift, WHITE),
            _road_quad(track, back, front, lat - half_w + w, lat - half_w, base_h, bank, lift, WHITE),
        ]
    return _merge(parts)


def build_rubber_groove(track: Track, height=None, bank=None) -> MeshData:
    """Dark rubbered-in racing groove, widest near corners and braking zones."""
    base_h = visual_height(track) if height is None else height
    k = track.curvature
    step = track.length / len(k)
    ahead = max(1, int(round(GROOVE_LOOKAHEAD_M / step)))
    stride = max(1, ahead // 6)
    zone = np.maximum.reduce([np.abs(np.roll(k, -d)) for d in range(0, ahead + 1, stride)])
    weight = np.clip(zone / GROOVE_CURVATURE, 0.0, 1.0)
    half_w = 0.5 * (GROOVE_BASE_W + (GROOVE_MAX_W - GROOVE_BASE_W) * weight)
    shift = np.clip(k / GROOVE_CURVATURE, -1.0, 1.0) * GROOVE_SHIFT_M
    lo = -track.w_right + half_w + GROOVE_MARGIN_M
    hi = track.w_left - half_w - GROOVE_MARGIN_M
    mid = np.clip(shift, np.minimum(lo, hi), np.maximum(lo, hi))
    left_lat, right_lat = mid + half_w, mid - half_w
    left = track.centre + track.normal * left_lat[:, None]
    right = track.centre + track.normal * right_lat[:, None]
    tilt = 0.0 if bank is None else np.tan(bank)
    h_left = base_h + left_lat * tilt + GROOVE_LIFT_M
    h_right = base_h + right_lat * tilt + GROOVE_LIFT_M
    return _strip(left, right, (h_left, h_right), np.tile(RUBBER, (len(base_h), 1)))


def build_drs_lines(track: Track, zones, height=None, bank=None) -> MeshData:
    """Green and white DRS activation and end lines across the road at each (start, end) zone."""
    if not zones:
        return _empty_mesh()
    base_h = visual_height(track) if height is None else height
    parts = []
    for start_s, end_s in zones:
        rs, ls = track.widths_at(start_s)
        re, le = track.widths_at(end_s)
        parts += [
            _road_quad(track, start_s, start_s + DRS_BAND_M, ls - LINE_WIDTH_M, -rs + LINE_WIDTH_M, base_h, bank, LINE_LIFT_M, DRS_GREEN),
            _road_quad(track, start_s + DRS_BAND_M, start_s + DRS_BAND_M + DRS_BORDER_M, ls - LINE_WIDTH_M, -rs + LINE_WIDTH_M, base_h, bank, LINE_LIFT_M, WHITE),
            _road_quad(track, end_s - DRS_BAND_M, end_s - DRS_BORDER_M, le - LINE_WIDTH_M, -re + LINE_WIDTH_M, base_h, bank, LINE_LIFT_M, DRS_GREEN),
            _road_quad(track, end_s - DRS_BORDER_M, end_s, le - LINE_WIDTH_M, -re + LINE_WIDTH_M, base_h, bank, LINE_LIFT_M, WHITE),
        ]
    return _merge(parts)


def build_brake_boards(track: Track, height=None) -> MeshData:
    """150 m, 100 m, and 50 m braking marker boards beside the road before heavy corners."""
    base_h = visual_height(track) if height is None else height
    parts = []
    for idx in _brake_entries(track):
        side = -1 if track.curvature[idx] > 0 else 1  # outside edge of the corner
        for count, dist in zip((3, 2, 1), BRAKE_DISTANCES_M):
            s = (track.s[idx] - dist) % track.length
            right, left = track.widths_at(s)
            lat = (left + BRAKE_BOARD_OFFSET_M) if side > 0 else (-right - BRAKE_BOARD_OFFSET_M)
            half_w = BRAKE_BOARD_W / 2
            if any(track.project(*track.pose_at(s, lat + d)[:2]).on_track for d in (-half_w, 0.0, half_w)):
                continue
            parts.append(_brake_board(track, s, lat, count, base_h))
    return _merge(parts)


def _brake_entries(track: Track) -> list[int]:
    """Station indices where heavy corners (|k| > 1/90) begin from straighter track."""
    abs_k = np.abs(track.curvature)
    step = track.length / len(abs_k)
    tight = abs_k > BRAKE_CURVATURE
    near, far = int(round(BRAKE_APPROACH_M[0] / step)), int(round(BRAKE_APPROACH_M[1] / step))
    accepted: list[int] = []
    for i in np.flatnonzero(tight & ~np.roll(tight, 1)):
        approach = abs_k[(np.arange(i - far, i - near)) % len(abs_k)]
        if len(approach) and approach.mean() >= BRAKE_APPROACH_CURVATURE:
            continue
        if accepted and abs(track.wrap_delta(float(track.s[i] - track.s[accepted[-1]]))) < BRAKE_MIN_GAP_M:
            continue
        accepted.append(int(i))
    if len(accepted) > 1 and abs(track.wrap_delta(float(track.s[accepted[0]] - track.s[accepted[-1]]))) < BRAKE_MIN_GAP_M:
        accepted.pop()
    return accepted


def _brake_board(track: Track, s: float, lat: float, count: int, base_h: np.ndarray) -> MeshData:
    """One 1.2 x 0.8 m white/red/black braking board on two short posts, facing oncoming cars."""
    cx, cz, heading = track.pose_at(s, lat)
    tx, tz = np.cos(heading), np.sin(heading)
    nx, nz = -tz, tx
    ground = float(np.interp(s % track.length, track.s, base_h, period=track.length))
    hw, y0, y1 = BRAKE_BOARD_W / 2, ground + BRAKE_BOARD_BOTTOM_M, ground + BRAKE_BOARD_BOTTOM_M + BRAKE_BOARD_H
    parts = [_box_at(cx + nx * dx, ground, cz + nz * dx, BRAKE_POST_SIZE_M, BRAKE_BOARD_BOTTOM_M, BLACK)
             for dx in (-hw * 0.65, hw * 0.65)]
    parts += [
        _face_quad(cx, cz, (nx, nz), (tx, tz), -hw, hw, y0, y1, -0.03, WHITE),
        _face_quad(cx, cz, (nx, nz), (tx, tz), -hw, hw, y0, y1, 0.03, BLACK),
        _face_quad(cx, cz, (nx, nz), (tx, tz), -hw, hw, y0, y0 + 0.09, -0.04, RED),
        _face_quad(cx, cz, (nx, nz), (tx, tz), -hw, hw, y1 - 0.09, y1, -0.04, RED),
    ]
    bar_w, gap = 0.14, 0.28
    for i in range(count):
        mid = (i - (count - 1) / 2) * gap
        parts.append(_face_quad(cx, cz, (nx, nz), (tx, tz), mid - bar_w / 2, mid + bar_w / 2, y0 + 0.16, y1 - 0.16, -0.04, BLACK))
    return _merge(parts)


def _post(x: float, base: float, z: float, colour) -> MeshData:
    return _box_at(x, base, z, POST_SIZE_M, POST_HEIGHT_M, colour)


def _box_at(x: float, base: float, z: float, size: float, height: float, colour) -> MeshData:
    r = size / 2
    ring = [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)]
    vertices = np.array([(a, base + up, b) for up in (0.0, height) for a, b in ring])
    sides = [t for i in range(4) for t in ((i, (i + 1) % 4, i + 4), ((i + 1) % 4, (i + 1) % 4 + 4, i + 4))]
    return MeshData(vertices, np.array(sides + [(4, 5, 6), (4, 6, 7)]), np.tile(colour, (8, 1)))


def _face_quad(cx, cz, normal, tangent, u0, u1, y0, y1, depth, colour) -> MeshData:
    nx, nz = normal
    tx, tz = tangent
    pts = [(cx + nx * u + tx * depth, y, cz + nz * u + tz * depth) for u, y in ((u0, y0), (u1, y0), (u1, y1), (u0, y1))]
    return MeshData(np.array(pts), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(colour, (4, 1)))


def _empty_mesh() -> MeshData:
    return MeshData(np.empty((0, 3)), np.empty((0, 3), dtype=int), np.empty((0, 4)))


def _surface_height(track: Track, s: float, lateral: float, base_h: np.ndarray, bank) -> float:
    s_mod = s % track.length
    h = float(np.interp(s_mod, track.s, base_h, period=track.length))
    tilt = 0.0 if bank is None else float(np.interp(s_mod, track.s, np.tan(bank), period=track.length))
    return h + lateral * tilt


def _road_quad(track: Track, s0: float, s1: float, lat_l: float, lat_r: float,
               base_h: np.ndarray, bank, lift: float, colour) -> MeshData:
    corners = [(s0, lat_l), (s1, lat_l), (s1, lat_r), (s0, lat_r)]
    verts = []
    for s, lat in corners:
        x, y, _ = track.pose_at(s, lat)
        verts.append((x, _surface_height(track, s, lat, base_h, bank) + lift, y))
    return MeshData(np.array(verts), np.array([[0, 1, 3], [1, 2, 3]]), np.tile(colour, (4, 1)))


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
    parts = [p for p in parts if len(p.vertices)]
    if not parts:
        return _empty_mesh()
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
