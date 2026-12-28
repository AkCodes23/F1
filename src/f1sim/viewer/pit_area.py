"""The pits as they are drawn: asphalt, paint, wall and garages, all built round the lane that cars really use.

The course of the lane comes from race/pitlane.py: the real one on current layouts. Everything beside it is an ESTIMATE [E]
of a typical Grand Prix pit. A lane that really runs through a tunnel (Yas Marina) is drawn on the level, across the circuit.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

from f1sim.race.pitlane import BOX_TO_GARAGE_M, LANE_TO_BOX_M, PitLane, _smooth, pit_lane
from f1sim.track.mesh import KERB_WIDTH_M, LINE_LIFT_M, MeshData
from f1sim.track.model import Track

from .shapes import at, boxes, merge, quads
from .pit_frame import BesideRoad, free_depth, sink
from .pit_teams import team_colours
from .terrain import EDGE_DROP_M, Terrain, drawn_height

TAPER_M = 30.0                # the asphalt widens over this length before the entry, and narrows after the exit [E]
SHOULDER_M = 3.0              # from the middle of the lane to the edge of the asphalt on the entry and exit roads [E]
STATION_M = 1.0
CAR_ROOM_M = 1.6              # half a car, and some room for its turning [E]
FILL_M = 16.0                 # a gap to the road up to this wide is paved, as it mostly is beside a pit wall [E]
FOLDS, BEND_SMOOTH = 0.95, 2  # asphalt on the inside of a bend ends before this share of its radius; stations of smoothing
MERGE_M = 4.0                 # nearer to the road than this the lane passes over to the road's own height
TUCK_M, TUCK_DROP_M = 0.3, 0.015  # the asphalt reaches this far under the road, so that no gap shows
HALF_LANE_M, PAINT_M = 2.0, 0.2
WALL_M, WALL_SIZE_M = 3.6, (0.4, 1.1)   # from the middle of the lane to the pit wall; its (thickness, height) [E]
PAVING_TILE_M = 7.0
GARAGE_DEPTH_M = 13.0
WALL_ROOM_M = 1.3             # from the middle of the wall to the road
DOOR_HEIGHT_M, PIER_M = 3.9, 1.7
HATCH_EVERY_M, HATCH_WIDTH_M = 7.0, 1.0
BOX_HALF_M = (3.6, 1.75)      # half length and half width of a painted box [E]
PAD_DROP_M, UNDER_M = 0.25, 0.6   # ground under the garages and under the asphalt, below the asphalt's level
RAIL_GAP_M = 1.5              # from the asphalt to the barrier behind it
RAIL_REACH_M, RAIL_LEAP_M = 40.0, 4.0  # how far from the road the pits push the barrier; a larger step leaves a gap
POST_VERTICES = 8             # of one marker post in track/mesh.py
ASPHALT, CONCRETE = np.array([1.0, 1.0, 1.0]), np.array([1.55, 1.53, 1.47])
PAINT, WALL, PLASTER, GLASS = (0.93, 0.93, 0.93), (0.80, 0.81, 0.83), (0.86, 0.87, 0.89), (0.30, 0.42, 0.52)


@dataclass(frozen=True)
class Surface:
    mesh: MeshData
    uvs: np.ndarray


@lru_cache(maxsize=4)
def pit_area(track: Track) -> PitArea | None:
    """None where the start straight has no room for a pit lane."""
    try:
        return PitArea(track, pit_lane(track))
    except ValueError:
        return None


class PitArea:
    """Everything is measured in the lane's own frame, because a real lane cuts corners and need not run beside the road.

    `along`: metres after the first station, which lies TAPER_M before the lane. Offsets count from the middle of the
    lane towards the garages. `edge` and `outer`: the two edges of the asphalt; `joined`: it meets the road at `edge`.
    `beside`: metres from the middle of the road to the middle of the lane, + = left.
    """

    def __init__(self, track: Track, lane: PitLane):
        self.track, self.lane = track, lane
        self._lay_frame()
        self._road = BesideRoad(track, self.road_s)
        self._ends = np.array([0.0, lane.length]) + TAPER_M
        self.limits = np.array([lane.limit_start, lane.limit_end]) + TAPER_M
        self._place_garages()
        ends = [self.garage + self.box_ahead * self.bay[:, None] * k for k in (-0.5, 0, 0.5)]
        self.depth = free_depth(track, np.vstack(ends), np.tile(self.box_out, (3, 1)), GARAGE_DEPTH_M, 4.0)
        self._pave()

    def _lay_frame(self) -> None:
        """Stations along the lane, and along the road's edge for TAPER_M before and after it."""
        track, lane = self.track, self.lane
        way = np.linspace(0.0, lane.length, int(lane.length / STATION_M) + 1)
        x, y, heading = lane.pose_at(way)
        before, after = np.arange(-TAPER_M, 0, STATION_M), np.arange(STATION_M, TAPER_M + 1, STATION_M)
        rows = []
        for shifts, k, s in ((before, 0, lane.entry_s), (after, -1, lane.exit_s)):
            lateral = track.project(x[k], y[k], hint_s=s).lateral
            rows.append(np.array([track.pose_at((s + shift) % track.length, lateral) for shift in shifts]))
        poses = np.vstack([rows[0], np.column_stack([x, y, heading]), rows[1]])
        self.along = TAPER_M + np.concatenate([before, way, lane.length + after])
        self.road_s = np.concatenate([lane.entry_s + before, lane.track_s_at(way), lane.exit_s + after]) % track.length
        self._centre = poses[:, :2]
        self.beside = np.array([track.project(px, py, hint_s=s).lateral for (px, py), s in zip(self._centre, self.road_s)])
        self._ahead = np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
        self._out = lane.garage_side * np.column_stack([-self._ahead[:, 1], self._ahead[:, 0]])
        self._tree = cKDTree(self._centre)

    def _pave(self) -> None:
        """Asphalt as far as the road where that is near, else a shoulder; the garages stand on the outer edge."""
        near, far = (self._road.reach(self._centre, sign * self._out) for sign in (-1, 1))
        heading = gaussian_filter1d(np.unwrap(np.arctan2(self._ahead[:, 1], self._ahead[:, 0])), BEND_SMOOTH, mode="nearest")
        bend = np.gradient(heading, self.along) * self.lane.garage_side
        near, far = (np.where(gap > FOLDS / np.maximum(inwards, 1e-6), np.inf, gap) for gap, inwards in ((near, -bend), (far, bend)))
        ease = lambda a, b: _smooth(np.clip((self.along - a) / (b - a), 0, 1))
        first, last = self.garages
        row = ease(first - TAPER_M, first) * (1 - ease(last, last + TAPER_M))
        wide = SHOULDER_M + (LANE_TO_BOX_M + BOX_TO_GARAGE_M - SHOULDER_M) * row
        wide = np.maximum(wide, self._drifting_in())
        filled = lambda gap: np.where(gap < FILL_M, gap, np.maximum(SHOULDER_M, FILL_M - 2 * (gap - FILL_M)))
        on_road = near < 0
        self.joined = (on_road & (far > near)) | (~on_road & (near < FILL_M))
        other = self._road.elsewhere(self._centre, self._out, far, self.road_s)
        self._joined_far = (on_road & (far <= near)) | (~on_road & (far < FILL_M) & (row < 0.01) & ~other)
        low, high = -filled(near), np.where(self._joined_far, np.where(on_road, wide, far), np.minimum(wide, np.abs(far)))
        begun = ease(0, TAPER_M) * (1 - ease(self._ends[1], self._ends[1] + TAPER_M))
        # With the middle of the lane on the road only the part beyond the road's nearer edge is paved
        far_side, near_side = on_road & (far > near), on_road & (far <= near)
        low = np.where(far_side, -far, np.where(near_side, -np.maximum(wide, -near), low))
        high = np.where(far_side, np.maximum(wide, -far), np.where(near_side, near, high))
        self.edge = np.where(near_side, high + (low - high) * begun, low)
        self.outer = np.where(near_side, high, low + (high - low) * begun)

    def _drifting_in(self) -> np.ndarray:
        """m from the middle of the lane to the outer side of a car that began at the edge of the road and moves over (PitStops._pose)."""
        track, lane = self.track, self.lane
        right, left = track.widths_at(lane.entry_s)
        beside = lane.side * track.project(*(float(v) for v in lane.pose_at(0.0)[:2]), hint_s=lane.entry_s).lateral
        begins = max((left if lane.side > 0 else right) - CAR_ROOM_M - beside, 0.0)
        way = self.along - TAPER_M
        return np.where(way < lane.fade, begins * _smooth(np.clip(1 - way / lane.fade, 0, 1)) + CAR_ROOM_M, 0.0)

    def _place_garages(self) -> None:
        """`garage` (T, 2): middle of each garage's front; `bay`: its width, so that neighbours touch in a bend."""
        lane = self.lane
        self.box = np.column_stack([lane.box_x, lane.box_y])
        self.box_ahead = np.column_stack([np.cos(lane.box_heading), np.sin(lane.box_heading)])
        self.box_out = lane.garage_side * np.column_stack([-self.box_ahead[:, 1], self.box_ahead[:, 0]])
        self.garage = self.box + self.box_out * BOX_TO_GARAGE_M
        self.bay = np.gradient(np.append(0, np.cumsum(np.hypot(*np.diff(self.garage, axis=0).T))))
        along = lane.box_d + TAPER_M
        half = (along[1] - along[0]) / 2
        self.garages = along[0] - half, along[-1] + half  # along, start and end of the building

    def _frame(self, along) -> tuple[np.ndarray, np.ndarray]:
        centre, out = (np.column_stack([np.interp(along, self.along, a[:, k]) for k in (0, 1)])
                       for a in (self._centre, self._out))
        return centre, out / np.hypot(*out.T)[:, None]

    def points(self, along, offset) -> np.ndarray:
        centre, out = self._frame(along)
        return centre + out * np.broadcast_to(offset, len(centre))[:, None]

    def place(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(along, offset, whether the point lies beside the area and not before or after it)."""
        distance, i = self._tree.query(points)
        away = points - self._centre[i]
        past = (away * self._ahead[i]).sum(axis=1)
        return self.along[i] + past, (away * self._out[i]).sum(axis=1), np.abs(past) < 0.2 * distance + 2

    def covers(self, points, margin: float = 0.0, inner: float = 0.0) -> np.ndarray:
        """Within `margin` of the asphalt or of the garages, and at least `inner` beyond the road's edge."""
        along, offset, beside = self.place(points)
        edge, outer, free = (np.interp(along, self.along, a) for a in (self.edge, self.outer, ~self.joined * 1.0))
        behind = (along > self.garages[0] - margin) & (along < self.garages[1] + margin)
        low = edge + np.where(free > 0.5, -margin, inner)
        return beside & (outer - edge > 0.05) & (offset > low) & (offset < outer + self.depth * behind + margin)

    def level(self, road, points) -> np.ndarray:
        """Height of the area. The lane and the boxes lie in the plane of the road at that stage, banking included, which is
        where cars are drawn. From there it passes over to the edge of the road beside it, and near the road it is the road's own."""
        along, offset, _ = self.place(points)
        s, lateral, beyond = self._road.place(points)
        height, tilt = drawn_height(road)[0], np.tan(road.bank)
        of_road, across = (np.interp(s, self.track.s, a, period=self.track.length) for a in (height, tilt))
        stage, tilted = (np.interp(self.road_s, self.track.s, a, period=self.track.length) for a in (height, tilt))
        of_lane = np.interp(along, self.along, stage + self.beside * tilted)
        boxes = (along > self.garages[0]) & (along < self.garages[1])
        aside = np.maximum(np.maximum(-offset - SHOULDER_M, offset - np.where(boxes, LANE_TO_BOX_M + BOX_TO_GARAGE_M, SHOULDER_M)), 0)
        beyond = np.maximum(beyond, 0)
        apart = _smooth(np.minimum(beyond / MERGE_M, 1)) * _smooth(beyond / np.maximum(beyond + aside, 1e-6))
        return (of_road + lateral * across) * (1 - apart) + of_lane * apart

    def raised(self, road, part) -> MeshData:
        """A part built on flat ground, standing on the area. With feet it stays upright."""
        vertices = part.mesh.vertices.copy()
        lift = self.level(road, vertices[:, [0, 2]])
        if part.foot is not None:
            lift = np.where(vertices[:, 1] > 0, self.level(road, part.foot), lift - PAD_DROP_M)
        vertices[:, 1] += lift
        return MeshData(vertices, part.mesh.triangles, part.mesh.colors)

    def surface(self, road) -> Surface:
        """Asphalt from the road's edge to the far side of the lane, and concrete in front of and in the garages."""
        seam = np.clip(HALF_LANE_M, self.edge, self.outer)
        paved = self.outer - self.edge > 0.05
        rows = [self.edge - TUCK_M * (self.joined & paved), seam, seam, self.outer + TUCK_M * (self._joined_far & paved)]
        concrete = np.clip((self.outer - seam) / (LANE_TO_BOX_M + BOX_TO_GARAGE_M - HALF_LANE_M), 0, 1) ** 4
        light = ASPHALT + (CONCRETE - ASPHALT) * concrete[:, None]
        along = np.linspace(*self.garages, 90)
        front = np.interp(along, self.along, self.outer)
        floor = [front, front + self.depth - 1]
        points = np.vstack([self._centre + self._out * r[:, None] for r in rows] + [self.points(along, r) for r in floor])
        n, m = len(self.along), len(along)
        triangles = np.vstack([_band(n, 0, n), _band(n, 2 * n, 3 * n), _band(m, 4 * n, 4 * n + m)])
        rgba = np.ones((len(points), 4))
        rgba[2 * n:4 * n, :3], rgba[4 * n:, :3] = np.vstack([light, light]), CONCRETE
        uvs = np.column_stack([np.concatenate([*rows, *floor]), np.concatenate([self.along] * 4 + [along] * 2)]) / PAVING_TILE_M
        height = self.level(road, points)
        height[:n] -= TUCK_DROP_M * self.joined
        height[3 * n:4 * n] -= TUCK_DROP_M * self._joined_far
        return Surface(MeshData(at(points, height), triangles, rgba), uvs)

    def paint(self, road, teams=None) -> MeshData:
        marks = [*self._lane_lines(), self._hatching(), *self._box_marks(teams)]
        ground = np.concatenate([corners for corners, _ in marks]).reshape(-1, 2)
        colours = np.vstack([np.broadcast_to(rgb, (len(corners), 3)) for corners, rgb in marks])
        return quads(at(ground, self.level(road, ground) + LINE_LIFT_M).reshape(-1, 4, 3), colours)

    def _lane_lines(self) -> list:
        """The line on either side of the lane, and the two lines across it between which the limit applies."""
        way = np.arange(self._ends[0], self._ends[1], 2.0)
        open_air = np.interp(way, self.lane.d + TAPER_M, self.lane.tunnel) < 0.5
        marks = []
        for side in (-1, 1):
            a, b = (self.points(way, side * HALF_LANE_M + d) for d in (-PAINT_M / 2, PAINT_M / 2))
            marks.append((np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)[open_air[:-1] & open_air[1:]], PAINT))
        for place in self.limits:
            corners = self.points(place + np.array([-0.3, 0.3, 0.3, -0.3]), HALF_LANE_M * np.array([-1, -1, 1, 1]))
            marks.append((corners[None], PAINT))
        return marks

    def _hatching(self) -> tuple:
        """Slanted stripes where nobody drives, between the road and the entry and exit roads."""
        way = np.arange(self._ends[0], self._ends[1] - 4, HATCH_EVERY_M)
        near, far = np.interp(way, self.along, self.edge) + 0.6, np.full(len(way), -HALF_LANE_M - 0.5)
        ramp = ((way < self.limits[0] - 6) | (way > self.limits[1] + 6)) & (far - near > 0.8)
        ramp &= (np.interp(way, self.along, self.joined * 1.0) > 0.99) & (np.interp(way, self.lane.d + TAPER_M, self.lane.tunnel) == 0)
        way, near, far = way[ramp], near[ramp], far[ramp]
        slant = (far - near) * np.where(way < self.limits[0], -0.5, 0.5)
        rows = [(way, near), (way + HATCH_WIDTH_M, near), (way + slant + HATCH_WIDTH_M, far), (way + slant, far)]
        return np.stack([self.points(a, o) for a, o in rows], axis=1), PAINT

    def _box_marks(self, teams) -> list:
        """White frame, a bar at the nose, and the team's colour between the box and its garage."""
        long, wide = BOX_HALF_M
        body, accent = team_colours(teams, len(self.box))
        rows = [(-long, long, -wide, -wide + 0.15, PAINT), (-long, long, wide - 0.15, wide, PAINT),
                (-long, -long + 0.15, -wide, wide, PAINT), (long - 0.15, long, -wide, wide, PAINT),
                (2.95, 3.25, -1.2, 1.2, accent), (-long, long, wide + 0.15, BOX_TO_GARAGE_M - 0.5, body),
                (-long, long, BOX_TO_GARAGE_M - 0.5, BOX_TO_GARAGE_M - 0.2, accent)]
        return [(np.stack([self.box + self.box_ahead * x + self.box_out * y for x, y in ((a, c), (b, c), (b, d), (a, d))],
                          axis=1), rgb) for a, b, c, d, rgb in rows]

    def solids(self, teams=None) -> tuple[MeshData, np.ndarray]:
        """Garages, pit wall and the teams' stands on it, on flat ground, with the foot of every vertex. `teams`: one for
        each box, see pit_teams.py."""
        body, accent = team_colours(teams, len(self.box))
        made = [self._garage_part(*row) for row in self._garage_rows(body, accent)] + self._wall(body, accent)
        feet = [mesh.vertices[:, [0, 2]] if spots is None else _feet(spots, mesh) for mesh, spots in made]
        return merge([mesh for mesh, _ in made]), np.vstack(feet)

    def _garage_rows(self, body, accent) -> list[tuple]:
        """(shift along, depth of the middle behind the front, height of the base, length, height, depth, colour)."""
        bay, door = self.bay, DOOR_HEIGHT_M
        side, tyres = (bay - PIER_M) / 2, bay / 2 - PIER_M - 0.5
        rows = [(sign * side, 4.5, 0, PIER_M, door, 9, PLASTER) for sign in (-1, 1)]
        rows += [(sign * (tyres - k), 4.6, 0, 0.75, 1.5, 0.75, (0.08, 0.08, 0.09)) for sign in (-1, 1) for k in (0, 0.9)]
        return rows + [(0, 11, 0, bay, 4.8, 4, PLASTER), (0, 8.9, 1.3, bay - 6, 1.7, 0.2, body),
                       (0, 4.7, door - 0.1, bay, 0.1, 8.8, (0.75, 0.76, 0.78)),          # ceiling
                       (0, 0.1, door, bay, 1.1, 0.5, body), (0, -0.2, door + 0.12, bay, 0.2, 0.1, accent),
                       (0, 6.5, door + 0.9, bay, 3.3, 9, GLASS), (0, 0.15, 5.0, bay, 0.9, 0.12, PLASTER),
                       (0, 6.3, 8.1, bay + 0.1, 0.45, 13, (0.94, 0.95, 0.96))]

    def _garage_part(self, shift, depth, base, long, high, deep, rgb) -> tuple[MeshData, np.ndarray]:
        n, share = len(self.garage), self.depth / GARAGE_DEPTH_M
        if depth > 0:
            depth, deep = depth * share, deep * share
        middle = self.garage + self.box_ahead * np.broadcast_to(shift, n)[:, None] + self.box_out * depth
        size = np.column_stack([np.broadcast_to(v, n) for v in (long, high, deep)])
        return boxes(at(middle, base), self.box_ahead, size, rgb), self.garage

    def _wall(self, body, accent) -> list[tuple[MeshData, np.ndarray | None]]:
        """Low wall beside the limited part of the lane, with a covered stand for every team. No feet: it follows the slope."""
        first, last = self._wall_ends()
        ends = np.linspace(first, last, int((last - first) / 4) + 1)
        line = self.points(ends, -WALL_M)
        step, middle = np.diff(line, axis=0), (line[1:] + line[:-1]) / 2
        long, (thick, high) = np.hypot(*step.T), WALL_SIZE_M
        made = []
        for base, tall, deep, rgb in ((0, high, thick, WALL), (high, 0.1, thick + 0.1, (0.75, 0.10, 0.10))):
            size = np.column_stack([long + 0.02, np.full(len(long), tall), np.full(len(long), deep)])
            made.append((boxes(at(middle, base), step / long[:, None], size, rgb), None))
        stand = self.box - self.box_out * (LANE_TO_BOX_M + WALL_M)
        for shift, base, size, rgb in ((-2.2, 0, (0.12, 2.7, 0.12), WALL), (2.2, 0, (0.12, 2.7, 0.12), WALL),
                                       (0, high, (3.6, 0.7, 0.3), (0.12, 0.13, 0.15)),
                                       (0, 2.7, (5, 0.22, 1.3), body), (0, 2.92, (5, 0.08, 1.0), accent)):
            made.append((boxes(at(stand + self.box_ahead * shift, base), self.box_ahead, size, rgb), stand))
        return made

    def _wall_ends(self) -> tuple[float, float]:
        """`along` where the wall begins and ends: round the boxes as far as there is room for it beside the road."""
        fade = self.lane.fade + TAPER_M  # cars still come over from the road before this
        room = (self.edge < -WALL_M - WALL_ROOM_M) | ~self.joined & (self.edge < 0)
        room &= (self.along >= max(self.limits[0], fade)) & (self.along <= self.limits[1])
        middle = int(np.searchsorted(self.along, np.mean(self.garages)))
        stops = np.flatnonzero(~room)
        before, after = stops[stops < middle], stops[stops > middle]
        return float(self.along[before[-1] + 1]), float(self.along[after[0] - 1])

    def ground(self) -> np.ndarray:
        """(N, 3) circles (x, y, radius) that cover the area, for keeping other objects off it."""
        lane = np.column_stack([self.points(self.along, (self.edge + self.outer) / 2), (self.outer - self.edge) / 2 + 1])
        behind = self.garage + self.box_out * self.depth / 2
        return np.vstack([lane[::2], np.column_stack([behind, np.full(len(behind), 11.0)])])

    def rail(self, setback, side: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per station of the circuit: how far the barrier stands off the road, and whether there is one.

        `setback`: where it would stand without the pits, one figure or one per station. `side`: +1 left, -1 right; by
        default the side of the pits."""
        track, side = self.track, side or self.lane.side
        away, keep = np.array(np.broadcast_to(setback, len(track.s)), dtype=float), np.ones(len(track.s), dtype=bool)
        edge, out = (track.left, track.normal) if side > 0 else (track.right, -track.normal)
        shifts, window = np.arange(0.5, RAIL_REACH_M, 0.5), self._road.window
        spots = edge[window, None] + out[window, None] * shifts[None, :, None]
        paved = self.covers(spots.reshape(-1, 2)).reshape(len(window), -1)
        furthest = np.where(paved.any(axis=1), shifts[len(shifts) - 1 - paved[:, ::-1].argmax(axis=1)], 0.0)
        away[window] = np.maximum(away[window], np.where(furthest > 0, furthest + RAIL_GAP_M, 0.0))
        along = self.place(edge[window] + out[window] * away[window, None])[0]
        keep[window] = (along < self.garages[0] - 2) | (along > self.garages[1] + 2) | (furthest == 0)
        leap = np.abs(np.roll(away, -1) - away) > RAIL_LEAP_M
        keep &= ~leap & ~self.covers(edge + out * away[:, None], margin=1.0)
        return away, keep

    def gantry_foot(self, s: float, usual: float) -> float:
        """Offset for a post beside the road at `s`: on the pit wall, or behind the entry or exit road."""
        right, left = self.track.widths_at(s)
        width, shifts = (left if self.lane.side > 0 else right), np.arange(0.0, RAIL_REACH_M, 0.25)
        spots = np.array([self.track.pose_at(s, self.lane.side * (width + shift))[:2] for shift in shifts])
        along, offset, _ = self.place(spots)
        first, last = self._wall_ends()
        if first < along[0] < last and offset[0] < -WALL_M:
            return float(width + np.interp(-WALL_M, offset, shifts))
        paved = self.covers(spots, margin=0.5)
        return max(usual, float(width + shifts[np.flatnonzero(paved)[-1]] + 1.0)) if paved.any() else usual


def _band(n: int, first: int, second: int) -> np.ndarray:
    """Triangles between two rows of n vertices that start at these numbers."""
    a, b = np.arange(n - 1) + first, np.arange(n - 1) + second
    return np.vstack([np.column_stack([a, a + 1, b]), np.column_stack([a + 1, b + 1, b])])


def _feet(spots, mesh: MeshData) -> np.ndarray:
    """`boxes` lists its vertices face by face, four for every box."""
    return np.tile(np.repeat(spots, 4, axis=0), (len(mesh.vertices) // (4 * len(spots)), 1))


def clear_posts(posts: MeshData, area: PitArea | None) -> MeshData:
    """The marker posts of track/mesh.py without those that would stand in the pits."""
    if area is None:
        return posts
    middle = posts.vertices.reshape(-1, POST_VERTICES, 3).mean(axis=1)
    keep = ~area.covers(middle[:, [0, 2]], 0.5)
    local = posts.triangles.reshape(len(keep), -1, 3) % POST_VERTICES
    triangles = local + (np.cumsum(keep) - 1)[:, None, None] * POST_VERTICES
    wide = np.repeat(keep, POST_VERTICES)
    return MeshData(posts.vertices[wide], triangles[keep].reshape(-1, 3), posts.colors[wide])


def clear_kerbs(kerbs: MeshData, area: PitArea | None) -> MeshData:
    """The painted kerbs of track/mesh.py without the blocks that would lie across the entry or exit road."""
    if area is None:
        return kerbs
    blocked = area.covers(kerbs.vertices[:, [0, 2]], margin=KERB_WIDTH_M, inner=0.1)
    return MeshData(kerbs.vertices, kerbs.triangles[~blocked[kerbs.triangles].any(axis=1)], kerbs.colors)


def graded(terrain: Terrain, area: PitArea | None, road) -> Terrain:
    """The same ground, dug out under the asphalt and levelled under the garages."""
    if area is None:
        return terrain
    old, width = terrain.mesh, area.outer - area.edge
    keep = ~area.covers(old.vertices[:, [0, 2]], margin=1.0, inner=0.05)
    behind = np.linspace(area.garages[0] - 4, area.garages[1] + 4, 48)
    front = np.interp(behind, area.along, area.outer)
    rows = [(area.along, area.outer, EDGE_DROP_M, width > 0.1)]
    rows += [(area.along, area.edge + share * width, UNDER_M, width > 2) for share in (0.3, 0.7)]
    rows.append((area.along, area.edge, EDGE_DROP_M, (width > 0.1) & ~area.joined))
    rows += [(behind, front + share * area.depth, PAD_DROP_M + EDGE_DROP_M, behind > 0) for share in (0.4, 0.8, 1.0)]
    for rim, way in ((area.edge, -1), (area.outer, 1)):  # the filled part begins or stops: close the ground there
        ends = np.flatnonzero(np.abs(np.diff(rim)) > 1.0)
        narrow = ends + (rim[ends + 1] * way < rim[ends] * way)
        rows += [(area.along[narrow], rim[ends] + share * (rim[ends + 1] - rim[ends]), EDGE_DROP_M, ends >= 0)
                 for share in np.linspace(0, 1, 9)]
    made = np.vstack([area.points(along, offset)[use] for along, offset, _, use in rows])
    drop = np.concatenate([np.full(np.count_nonzero(use), d) for _, _, d, use in rows])
    nearest = cKDTree(old.vertices[:, [0, 2]]).query(made)[1]
    vertices = np.vstack([old.vertices[keep], at(made, area.level(road, made) - drop)])
    mesh = Delaunay(vertices[:, [0, 2]])
    of_road = np.abs(area._road.place(vertices[:, [0, 2]])[2]) < 0.05
    vertices[:, 1] = sink(mesh, vertices[:, 1], of_road, area.surface(road).mesh)
    result = copy.copy(terrain)
    result.at = LinearNDInterpolator(mesh, vertices[:, 1], fill_value=terrain.mean)
    result.mesh = MeshData(vertices, mesh.simplices, np.vstack([old.colors[keep], old.colors[nearest]]))
    return result
