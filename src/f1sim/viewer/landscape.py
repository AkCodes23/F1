"""Procedural scenery around a circuit: trees, stands, pits, buildings, barriers, fences, boards and hills.

Pure numpy. It suits each circuit's setting but is invented: it does not copy the real buildings.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from f1sim.race.grid import start_line
from f1sim.track.mesh import MeshData, find_crossings, visual_height

from .floodlights import NONE, feet_of, masts
from .foliage import cards, crowd
from .landmarks import landmarks
from .look import look_of
from .pit_area import pit_area
from .runoff_ground import runoff_ground
from .shapes import EMPTY, at, boxes, merge, quads, shadows
from .start_lights import lamp_panel
from .themes import THEMES
from .trackside import FENCE_BACK_M, barriers, boards, fences, sides

VERGE_M, BARRIER_M, STREET_BARRIER_M = 14.0, 17.0, 3.5
BARRIER_ROOM_M = 0.2  # from the painted or loose ground to the barrier
BEHIND_FENCE_M = 3.0  # from the catch fence to anything that stands behind it
STREET_FRONT_M = 34.0  # from a street circuit's edge to the middle of the nearest buildings
STAND_LENGTH_M, STAND_ROWS, ROW_DEPTH_M, ROW_RISE_M = 50.0, 12, 0.95, 0.62
STAND_SETBACK_M = 24.0
CORNER_STANDS = 7
GANTRY_M = 28.0  # after the start line: from pole the lamps are then below the buttons at the top of the window [E]
WINDOW_TILE_M = 14.0  # the facade texture is four floors
GROUND_TILE_M = 9.0
CITY_HEIGHT_M = 60.0  # taller themes put their buildings further away, as a skyline
PAINT = np.array([(0.93, 0.91, 0.86), (0.80, 0.72, 0.62), (0.72, 0.78, 0.84), (0.95, 0.95, 0.95), (0.70, 0.50, 0.42)])


@dataclass(frozen=True)
class Part:
    mesh: MeshData
    uvs: np.ndarray | None = None
    foot: np.ndarray | None = None  # (V, 2) ground position of the object each vertex belongs to


def build_landscape(track, name: str, teams=None) -> dict[str, Part]:
    """`teams`: whose garage each box is, see pit_teams.py."""
    theme = THEMES[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    site, area = _Site(track), pit_area(track)
    if area:
        site.reserve(area.ground())
    setback = STREET_BARRIER_M if theme.street else BARRIER_M
    lines = sides(track, site.gap, setback, area)
    site.fence(np.column_stack([line.away for line in lines]))
    pits, feet = area.solids(teams) if area else (EMPTY, None)
    look = look_of(name)
    stands, people = _stands(track, site, rng, area)
    large, spots = landmarks(track, site, theme, np.random.default_rng(zlib.crc32(name.encode()) + 1))
    lights = masts(track, lines, lambda p: (site.gap(p) > BARRIER_ROOM_M) & site.free(p, 0.6)) if look.floodlit else NONE
    walls, roofs = _buildings(track, site, theme, rng)
    forest, shade = _trees(track, site, theme, rng, look.sun_way)
    steel_foot, lamp_foot = feet_of(lights)
    barrier = np.column_stack([line.away for line in lines]) - BARRIER_ROOM_M
    gantry, reds = _gantry(track, area)
    return {"shadows": Part(shade), "stands": Part(stands), "pits": Part(pits, foot=feet),
            "gantry": Part(gantry), **{f"start light {k}": Part(red) for k, red in enumerate(reds, 1)},
            "barriers": Part(barriers(lines, theme.street)), "trees": forest, "crowd": people,
            "masts": Part(lights.steel, foot=steel_foot), "lamps": Part(lights.lamps, foot=lamp_foot),
            "fences": Part(*fences(lines)), "boards": Part(*boards(lines)),
            "walls": walls, "roofs": roofs, "bridge": Part(_bridge(track, theme)),
            "runoff": Part(runoff_ground(track, float(barrier.max()), area, theme.runoff, barrier)),
            "landmarks": Part(large, foot=spots), "hills": Part(_hills(track, theme, rng))}


class _Site:
    """Knows where the road is and where objects already stand."""

    def __init__(self, track):
        self._road = cKDTree(track.centre)
        self._half = np.maximum(track.w_left, track.w_right)
        self._taken = np.zeros((0, 3))
        self._track = track
        self._fence = np.zeros((len(track.s), 2))

    def fence(self, away) -> None:
        """(n, 2) metres from the road's edge, left and right, to the barrier: nothing may stand before its fence."""
        self._fence = np.asarray(away, dtype=float) + FENCE_BACK_M + BEHIND_FENCE_M

    def fence_at(self, s: float, side: int, reach: float = 0.0) -> float:
        """Metres from the road's edge to where things may stand on side +1 (left) or -1 (right), the most within `reach`
        metres of `s`."""
        track = self._track
        near = np.abs((track.s - s + track.length / 2) % track.length - track.length / 2) <= max(reach, track.length / len(track.s))
        return float(self._fence[near, 0 if side > 0 else 1].max())

    def behind_fence(self, points) -> np.ndarray:
        """Whether each point lies behind the catch fence of the nearest piece of road."""
        _, i = self._road.query(points)
        lateral = ((points - self._track.centre[i]) * self._track.normal[i]).sum(axis=1)
        return self.gap(points) >= self._fence[i, np.where(lateral > 0, 0, 1)]

    def gap(self, points) -> np.ndarray:
        """Metres from each point to the nearest road edge, anywhere on the lap."""
        distance, i = self._road.query(points)
        return distance - self._half[i]

    def free(self, points, radius: float) -> np.ndarray:
        if not len(self._taken):
            return np.ones(len(points), dtype=bool)
        apart = np.hypot(points[:, None, 0] - self._taken[None, :, 0], points[:, None, 1] - self._taken[None, :, 1])
        return (apart > self._taken[None, :, 2] + radius).all(axis=1)

    def reserve(self, circles) -> None:
        """Keep (x, y, radius) free, however near the road that is."""
        self._taken = np.vstack([self._taken, circles])

    def claim(self, points, radius: float, margin: float) -> bool:
        """Reserve the ground if it is free and at least `margin` metres off every road."""
        points = np.atleast_2d(points)
        if (self.gap(points) < margin).any() or not self.behind_fence(points).all() or not self.free(points, radius).all():
            return False
        self._taken = np.vstack([self._taken, np.column_stack([points, np.full(len(points), radius)])])
        return True


def _frame(track, s, side, setback):
    """Point `setback` metres outside the road edge, the direction of travel, and the way out."""
    right, left = track.widths_at(s)
    x, y, heading = track.pose_at(s, side * ((left if side > 0 else right) + setback))
    forward = np.array([np.cos(heading), np.sin(heading)])
    return np.array([x, y]), forward, side * np.array([-forward[1], forward[0]])


def _sides(track):
    return (track.left, track.normal), (track.right, -track.normal)


def _stands(track, site, rng, area) -> tuple[MeshData, Part]:
    """Grandstands along the start straight and outside the biggest corners."""
    spots = [(k * (STAND_LENGTH_M + 6), -area.lane.side if area else 1) for k in range(-3, 4)]
    bend = np.abs(track.curvature)
    for _ in range(CORNER_STANDS):
        i = int(bend.argmax())
        outside = -1 if track.curvature[i] > 0 else 1
        spots += [(track.s[i] + shift, outside) for shift in (-45, 15)]
        away = np.abs((track.s - track.s[i] + track.length / 2) % track.length - track.length / 2)
        bend = np.where(away < 250, 0, bend)
    made = [_stand(*frame, rng) for s, side in spots if (frame := _stand_frame(track, site, s, side))]
    people = Part(merge([rows for _, rows, _ in made]), np.vstack([uvs for *_, uvs in made] or [np.zeros((0, 2))]))
    return merge([stand for stand, *_ in made]), people


def _stand_frame(track, site, s, side):
    front, forward, out = _frame(track, s, side, max(STAND_SETBACK_M, site.fence_at(s, side, STAND_LENGTH_M)))
    depth = STAND_ROWS * ROW_DEPTH_M + 2
    footprint = [front + forward * a * STAND_LENGTH_M / 2 + out * d
                 for a in (-1, -0.5, 0, 0.5, 1) for d in (0, depth / 2, depth)]
    return (front, forward, out) if site.claim(footprint, 6.0, BARRIER_M + 1.5) else None


def _stand(front, forward, out, rng) -> tuple[MeshData, MeshData, np.ndarray]:
    """Steps, roof and walls; the people on it, and their uvs."""
    rows, depth, half = np.arange(STAND_ROWS), STAND_ROWS * ROW_DEPTH_M, STAND_LENGTH_M / 2
    step_height = 1.2 + rows * ROW_RISE_M
    middle = front + out * ((rows + 0.5) * ROW_DEPTH_M)[:, None]
    steps = boxes(at(middle, 0.0), forward, np.column_stack([np.full(STAND_ROWS, STAND_LENGTH_M), step_height, np.full(STAND_ROWS, ROW_DEPTH_M)]),
                  (0.66, 0.67, 0.69))
    people, uvs = crowd(middle - forward * (half - 0.4), middle + forward * (half - 0.4), step_height, rng)
    top = 1.2 + depth / ROW_DEPTH_M * ROW_RISE_M + 4.2
    parts = [steps, boxes(at((front - out * 0.12)[None], 0), forward, (STAND_LENGTH_M, 2.1, 0.12), (0.16, 0.20, 0.30)),   # its front wall
             boxes(at((front + out * (depth + 0.3))[None], 0), forward, (STAND_LENGTH_M, top, 0.4), (0.82, 0.84, 0.87)),
             boxes(at((front + out * depth * 0.55)[None], top), forward, (STAND_LENGTH_M + 1, 0.35, depth + 2), (0.92, 0.93, 0.95)),
             boxes(at((front - out * 0.55)[None], top - 0.35), forward, (STAND_LENGTH_M + 1, 0.9, 0.15), (0.75, 0.12, 0.14))]   # edge of the roof
    ends = np.linspace(-half + 1, half - 1, 6)[:, None]
    for share, wide in ((0.75, 0.30), (0.02, 0.18)):
        parts.append(boxes(at(front + out * depth * share + forward * ends, 0), forward, (wide, top, wide), (0.55, 0.57, 0.6)))
    return merge(parts), people, uvs


def _gantry(track, area) -> tuple[MeshData, list[MeshData]]:
    """The start lights before the grid: all that stands there, and the reds of each column while they are on."""
    s = (start_line(track) + GANTRY_M) % track.length
    x, y, heading = track.pose_at(s)
    centre, forward = np.array([x, y]), np.array([np.cos(heading), np.sin(heading)])
    out = np.array([-forward[1], forward[0]])
    right, left = (width + 2.5 for width in track.widths_at(s))
    if area and area.lane.side > 0:
        left = area.gantry_foot(s, left)
    elif area:
        right = area.gantry_foot(s, right)
    feet = centre + out * np.array([[left], [-right]])
    middle = (centre + out * (left - right) / 2)[None]
    panel, reds = lamp_panel(centre - forward * 0.5, forward)
    return merge([boxes(at(feet, 0), forward, (0.5, 7.4, 0.5), (0.35, 0.36, 0.40)),
                  boxes(at(middle, 6.4), forward, (0.7, 1.4, left + right), (0.14, 0.15, 0.18)), panel]), reds


def _scatter(track, site, rng, count, near, far, radius) -> np.ndarray:
    """Random clustered points `near` to `far` metres from the road and clear of other objects."""
    clumps = track.centre[rng.integers(len(track.s), size=max(1, count // 12))]
    clumps = clumps + rng.normal(0, far * 0.5, clumps.shape)
    points = clumps[rng.integers(len(clumps), size=count * 5)] + rng.normal(0, 28, (count * 5, 2))
    gap = site.gap(points)
    points = points[(gap > near) & (gap < far)]
    return points[site.free(points, radius) & site.behind_fence(points)][:count]


def _trees(track, site, theme, rng, sun) -> tuple[Part, MeshData]:
    spots = _scatter(track, site, rng, theme.trees, BARRIER_M + 8, 330, 5.0)
    n = len(spots)
    height = rng.uniform(8, 17, n) * (0.75 if theme.tree_kind == "palm" else 1.0)
    tint = rng.uniform(0.78, 1.22, (n, 1)) * rng.uniform(0.93, 1.07, (n, 3))
    mesh, uvs = cards(theme.tree_kind, spots, height, rng.uniform(0, 2 * np.pi, n), tint)
    return Part(mesh, uvs, np.repeat(spots, len(mesh.vertices) // max(n, 1), axis=0)), shadows(spots, height, sun)


def _buildings(track, site, theme, rng) -> tuple[Part, Part]:
    low, high = theme.building_height
    near, far = (160, 1100) if high > CITY_HEIGHT_M else (60, 600)
    if theme.street:
        near, far = STREET_FRONT_M, 500
    spots = [p for p in _scatter(track, site, rng, theme.buildings * 4, near, far, 25.0) if site.claim(p, 24.0, near)]
    spots = np.array(spots[: theme.buildings]).reshape(-1, 2)
    n = len(spots)
    if n == 0:
        return Part(EMPTY, np.zeros((0, 2))), Part(EMPTY)
    size = np.column_stack([rng.uniform(16, 34, n), low + (high - low) * rng.random(n) ** 2, rng.uniform(13, 24, n)])
    turn = rng.uniform(0, np.pi, n)
    block = boxes(at(spots, 0), np.column_stack([np.cos(turn), np.sin(turn)]), size, PAINT[rng.integers(len(PAINT), size=n)])
    run = np.concatenate([size[:, 0], size[:, 0], size[:, 2], size[:, 2]]) / WINDOW_TILE_M
    rise = np.tile(size[:, 1], 4) / WINDOW_TILE_M
    uvs = np.zeros((4 * n, 4, 2))
    uvs[:, 1:3, 0], uvs[:, 2:, 1] = run[:, None], rise[:, None]
    split = 16 * n  # walls first, then roofs
    is_wall = block.triangles.max(axis=1) < split
    walls = MeshData(block.vertices[:split], block.triangles[is_wall], block.colors[:split])
    roofs = MeshData(block.vertices[split:], block.triangles[~is_wall] - split, block.colors[split:] * [0.6, 0.6, 0.62, 1])
    foot = np.repeat(spots, 4, axis=0)
    return Part(walls, uvs.reshape(-1, 2), np.tile(foot, (4, 1))), Part(roofs, foot=foot)


def _bridge(track, theme) -> MeshData:
    """Grass banks and a deck edge under raised road, open where the lower road passes through."""
    h = visual_height(track)
    if not h.any():
        return EMPTY
    passing = np.zeros(len(h), dtype=bool)
    for lower, _ in find_crossings(track):
        x, y, _ = track.pose_at(lower)
        passing |= (h > 0.3) & (np.hypot(*(track.centre - (x, y)).T) < 22)
    parts = []
    for edge, out in _sides(track):
        foot = edge + out * np.minimum(1.6 * h, VERGE_M)[:, None]
        for keep, bottom, low, rgb in (((h > 0.05) & ~passing, foot, 0 * h, np.array(theme.grass) * 0.9),
                                       (passing, edge, h - 1.0, (0.62, 0.62, 0.64))):
            top, base = at(edge, h - 0.02), at(bottom, low)
            ring = np.stack([top, np.roll(top, -1, axis=0), np.roll(base, -1, axis=0), base], axis=1)
            parts.append(quads(ring[keep], rgb))
    return merge(parts)


def _hills(track, theme, rng) -> MeshData:
    """Three ridges on the horizon, paler with distance."""
    low, high = track.centre.min(axis=0), track.centre.max(axis=0)
    middle, reach = (low + high) / 2, float((high - low).max()) / 2
    angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    i, j = np.arange(360), (np.arange(360) + 1) % 360
    horizon, parts = np.array(theme.horizon), []
    for distance, share, haze in ((6500, 1.0, 0.72), (5000, 0.62, 0.52), (3800, 0.34, 0.32)):
        waves = sum(rng.uniform(0.4, 1) / k**0.75 * np.sin(k * angle + rng.uniform(0, 2 * np.pi))
                    for k in (2, 3, 5, 8, 13, 21, 34, 55))
        top = theme.hill_height * share * (0.25 + 0.75 * (waves - waves.min()) / np.ptp(waves))
        ring = middle + (reach + distance) * np.column_stack([np.cos(angle), np.sin(angle)])
        crest = np.array(theme.hill_colour) * (1 - haze) + horizon * haze
        rgba = np.ones((720, 4))
        rgba[:360, :3], rgba[360:, :3] = crest * 0.6 + horizon * 0.4, crest
        parts.append(MeshData(np.vstack([at(ring, -60.0), at(ring, top)]),
                              np.vstack([np.column_stack([i, j, i + 360]), np.column_stack([j, j + 360, i + 360])]), rgba))
    return merge(parts)
