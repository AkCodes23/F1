"""The pits as they are drawn: asphalt, paint, wall and garages, all built round the lane that cars really use.

The lane comes from race/pitlane.py, which is itself approximate. Sizes are ESTIMATES [E] of a typical Grand Prix pit.
Offsets are metres from the middle of the road towards the pits, so they are positive on either side.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

from f1sim.race.pitlane import BOX_TO_GARAGE_M, LANE_TO_BOX_M, PitLane, pit_lane
from f1sim.track.mesh import KERB_WIDTH_M, LINE_LIFT_M, MeshData
from f1sim.track.model import Track

from .liveries import LIVERIES
from .shapes import at, boxes, merge, quads
from .terrain import EDGE_DROP_M, Terrain, drawn_height

TAPER_M = 30.0                # the asphalt widens over this length before the entry, and narrows after the exit [E]
SHOULDER_M = 3.0              # from the middle of the lane to the edge of the asphalt on the entry and exit roads [E]
HALF_LANE_M, PAINT_M = 2.0, 0.2
WALL_M, WALL_SIZE_M = 3.6, (0.4, 1.1)   # from the middle of the lane to the pit wall; its (thickness, height) [E]
PAVING_TILE_M = 7.0
GARAGE_DEPTH_M = 13.0
DOOR_HEIGHT_M, PIER_M = 3.9, 1.7
HATCH_EVERY_M, HATCH_WIDTH_M = 7.0, 1.0
BOX_HALF_M = (3.6, 1.75)      # half length and half width of a painted box [E]
PAD_DROP_M, UNDER_M = 0.25, 0.6   # ground under the garages and under the asphalt, below the asphalt's level
RAIL_GAP_M = 1.5              # from the asphalt to the barrier behind it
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
    """`along`: metres after the first station of the area. `edge`, `lateral` and `outer` are offsets per station."""

    def __init__(self, track: Track, lane: PitLane):
        self.track, self.lane = track, lane
        self._start = lane.entry_s - TAPER_M
        away = (track.s - self._start) % track.length
        order = np.argsort(away)
        self.stations = order[: np.searchsorted(away[order], (lane.exit_s + TAPER_M - self._start) % track.length)]
        self.along = away[self.stations]
        self._centre, self._ahead = track.centre[self.stations], track.tangent[self.stations]
        self._out = lane.side * track.normal[self.stations]
        self._tree = cKDTree(self._centre)
        self.edge = (track.w_left if lane.side > 0 else track.w_right)[self.stations]
        self._ends = self._along_at(np.array([0.0, lane.length]))
        self.limits = self._along_at(np.array([lane.limit_start, lane.limit_end]))
        self.lateral = self._lane_offset(self.along)
        self.outer = np.maximum(self.edge, self._outer())
        self._place_garages()

    def _along_at(self, d) -> np.ndarray:
        return (self.lane.track_s_at(d) - self._start) % self.track.length

    def _lane_offset(self, along) -> np.ndarray:
        """Offset of the middle of the lane; constant beyond its ends."""
        way = (self.lane.track_s - self._start) % self.track.length
        centre, out = self._frame(way)
        return np.interp(along, way, ((np.column_stack([self.lane.x, self.lane.y]) - centre) * out).sum(axis=1))

    def _outer(self) -> np.ndarray:
        """Edge of the asphalt: a shoulder beside the entry and exit roads, the garages beside the boxes."""
        (first, last), (entry, leave) = self.limits, self._ends

        def ease(a, b):
            t = np.clip((self.along - a) / (b - a), 0, 1)
            return t * t * (3 - 2 * t)

        to_garage = ease(entry, first) * (1 - ease(last, leave))
        begun = ease(entry - TAPER_M, entry) * (1 - ease(leave, leave + TAPER_M))
        wide = self.lateral + SHOULDER_M + (LANE_TO_BOX_M + BOX_TO_GARAGE_M - SHOULDER_M) * to_garage
        return self.edge + (wide - self.edge) * begun

    def _place_garages(self) -> None:
        """`garage` (T, 2): middle of each garage's front; `bay`: its width, so that neighbours touch in a bend."""
        lane = self.lane
        self.box = np.column_stack([lane.box_x, lane.box_y])
        self.box_ahead = np.column_stack([np.cos(lane.box_heading), np.sin(lane.box_heading)])
        self.box_out = lane.side * np.column_stack([-self.box_ahead[:, 1], self.box_ahead[:, 0]])
        self.garage = self.box + self.box_out * BOX_TO_GARAGE_M
        self.bay = np.gradient(np.append(0, np.cumsum(np.hypot(*np.diff(self.garage, axis=0).T))))
        along = (lane.box_s - self._start) % self.track.length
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
        edge, outer = (np.interp(along, self.along, a) for a in (self.edge, self.outer))
        behind = (along > self.garages[0] - margin) & (along < self.garages[1] + margin)
        return beside & (outer - edge > 0.05) & (offset > edge + inner) & (offset < outer + GARAGE_DEPTH_M * behind + margin)

    def level(self, road, points) -> np.ndarray:
        """Height of the area: the road's own slope and banking carried on outwards, which is where cars are drawn."""
        along, offset, _ = self.place(points)
        height, tilt = drawn_height(road)[0], self.lane.side * np.tan(road.bank)
        offset = np.minimum(offset, np.interp(along, self.along, self.outer))
        return np.interp(along, self.along, height[self.stations]) + offset * np.interp(along, self.along, tilt[self.stations])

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
        seam = np.clip(self.lateral + HALF_LANE_M, self.edge, self.outer)
        rows = [self.edge, seam, seam, self.outer]
        concrete = np.clip((self.outer - seam) / (LANE_TO_BOX_M + BOX_TO_GARAGE_M - HALF_LANE_M), 0, 1) ** 4
        light = ASPHALT + (CONCRETE - ASPHALT) * concrete[:, None]
        along = np.linspace(*self.garages, 90)
        front = np.interp(along, self.along, self.outer)
        floor = [front, front + GARAGE_DEPTH_M - 1]
        points = np.vstack([self._centre + self._out * r[:, None] for r in rows] + [self.points(along, r) for r in floor])
        n, m = len(self.along), len(along)
        triangles = np.vstack([_band(n, 0, n), _band(n, 2 * n, 3 * n), _band(m, 4 * n, 4 * n + m)])
        rgba = np.ones((len(points), 4))
        rgba[2 * n:4 * n, :3], rgba[4 * n:, :3] = np.vstack([light, light]), CONCRETE
        uvs = np.column_stack([np.concatenate([*rows, *floor]), np.concatenate([self.along] * 4 + [along] * 2)]) / PAVING_TILE_M
        return Surface(MeshData(at(points, self.level(road, points)), triangles, rgba), uvs)

    def paint(self, road) -> MeshData:
        marks = [*self._lane_lines(), self._hatching(), *self._box_marks()]
        ground = np.concatenate([corners for corners, _ in marks]).reshape(-1, 2)
        colours = np.vstack([np.broadcast_to(rgb, (len(corners), 3)) for corners, rgb in marks])
        return quads(at(ground, self.level(road, ground) + LINE_LIFT_M).reshape(-1, 4, 3), colours)

    def _lane_lines(self) -> list:
        """The line on either side of the lane, and the two lines across it between which the limit applies."""
        way = np.arange(self._ends[0], self._ends[1], 2.0)
        middle = self._lane_offset(way)
        marks = []
        for side in (-1, 1):
            a, b = (self.points(way, middle + side * HALF_LANE_M + d) for d in (-PAINT_M / 2, PAINT_M / 2))
            marks.append((np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1), PAINT))
        for place in self.limits:
            near, far = self._lane_offset(np.array([place]))[0] + HALF_LANE_M * np.array([-1, 1])
            corners = self.points(place + np.array([-0.3, 0.3, 0.3, -0.3]), np.array([near, near, far, far]))
            marks.append((corners[None], PAINT))
        return marks

    def _hatching(self) -> tuple:
        """Slanted stripes where nobody drives, between the road and the entry and exit roads."""
        way = np.arange(self._ends[0], self._ends[1] - 4, HATCH_EVERY_M)
        near = np.interp(way, self.along, self.edge) + 0.6
        far = self._lane_offset(way) - HALF_LANE_M - 0.5
        ramp = ((way < self.limits[0] - 6) | (way > self.limits[1] + 6)) & (far - near > 0.8)
        way, near, far = way[ramp], near[ramp], far[ramp]
        slant = (far - near) * np.where(way < self.limits[0], -0.5, 0.5)
        rows = [(way, near), (way + HATCH_WIDTH_M, near), (way + slant + HATCH_WIDTH_M, far), (way + slant, far)]
        return np.stack([self.points(a, o) for a, o in rows], axis=1), PAINT

    def _box_marks(self) -> list:
        """White frame, a bar at the nose, and the team's colour between the box and its garage."""
        long, wide = BOX_HALF_M
        body, accent = self._team_colours()
        rows = [(-long, long, -wide, -wide + 0.15, PAINT), (-long, long, wide - 0.15, wide, PAINT),
                (-long, -long + 0.15, -wide, wide, PAINT), (long - 0.15, long, -wide, wide, PAINT),
                (2.95, 3.25, -1.2, 1.2, accent), (-long, long, wide + 0.15, BOX_TO_GARAGE_M - 0.5, body),
                (-long, long, BOX_TO_GARAGE_M - 0.5, BOX_TO_GARAGE_M - 0.2, accent)]
        return [(np.stack([self.box + self.box_ahead * x + self.box_out * y for x, y in ((a, c), (b, c), (b, d), (a, d))],
                          axis=1), rgb) for a, b, c, d, rgb in rows]

    def _team_colours(self) -> tuple[np.ndarray, np.ndarray]:
        """(body, accent) per box, 0..1. Box k belongs to team k of the liveries."""
        teams = [LIVERIES[k % len(LIVERIES)] for k in range(len(self.box))]
        return np.array([t.body for t in teams]) / 255, np.array([t.accent for t in teams]) / 255

    def solids(self) -> tuple[MeshData, np.ndarray]:
        """Garages, pit wall and the teams' stands on it, on flat ground, with the foot of every vertex."""
        body, accent = self._team_colours()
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
        n = len(self.garage)
        middle = self.garage + self.box_ahead * np.broadcast_to(shift, n)[:, None] + self.box_out * depth
        size = np.column_stack([np.broadcast_to(v, n) for v in (long, high, deep)])
        return boxes(at(middle, base), self.box_ahead, size, rgb), self.garage

    def _wall(self, body, accent) -> list[tuple[MeshData, np.ndarray | None]]:
        """Low wall beside the limited part of the lane, with a covered stand for every team. No feet: it follows the slope."""
        ends = np.linspace(*self.limits, int(np.ptp(self.limits) / 4) + 1)
        line = self.points(ends, self._lane_offset(ends) - WALL_M)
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

    def ground(self) -> np.ndarray:
        """(N, 3) circles (x, y, radius) that cover the area, for keeping other objects off it."""
        lane = np.column_stack([self.points(self.along, (self.edge + self.outer) / 2), (self.outer - self.edge) / 2 + 1])
        behind = self.garage + self.box_out * GARAGE_DEPTH_M / 2
        return np.vstack([lane[::2], np.column_stack([behind, np.full(len(behind), 11.0)])])

    def rail(self, setback: float) -> tuple[np.ndarray, np.ndarray]:
        """Per station of the circuit, for this side: how far the barrier stands off the road, and whether there is one."""
        away, keep = np.full(len(self.track.s), setback), np.ones(len(self.track.s), dtype=bool)
        away[self.stations] = np.maximum(setback, self.outer - self.edge + RAIL_GAP_M)
        keep[self.stations] = (self.along < self.garages[0] - 2) | (self.along > self.garages[1] + 2)
        return away, keep

    def gantry_foot(self, s: float, usual: float) -> float:
        """Offset for a post beside the road at `s`: on the pit wall, or behind the entry or exit road."""
        along = (s - self._start) % self.track.length
        if along > self.along[-1]:
            return usual
        if self.limits[0] < along < self.limits[1]:
            return float(self._lane_offset(np.array([along]))[0] - WALL_M)
        return max(usual, float(np.interp(along, self.along, self.outer)) + 1.0)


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
    rows += [(behind, front + d, PAD_DROP_M + EDGE_DROP_M, behind > 0) for d in (5.0, 10.0, GARAGE_DEPTH_M)]
    made = np.vstack([area.points(along, offset)[use] for along, offset, _, use in rows])
    drop = np.concatenate([np.full(np.count_nonzero(use), d) for _, _, d, use in rows])
    nearest = cKDTree(old.vertices[:, [0, 2]]).query(made)[1]
    vertices = np.vstack([old.vertices[keep], at(made, area.level(road, made) - drop)])
    mesh = Delaunay(vertices[:, [0, 2]])
    result = copy.copy(terrain)
    result.at = LinearNDInterpolator(mesh, vertices[:, 1], fill_value=terrain.mean)
    result.mesh = MeshData(vertices, mesh.simplices, np.vstack([old.colors[keep], old.colors[nearest]]))
    return result
