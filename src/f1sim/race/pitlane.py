"""The pit lane of a circuit: the real one (real_pitlanes.py) where it is known for this road, else an approximation.

In a real lane the course, the length and the limit lines are real. The places of the single boxes, their number and
their distance from the lane are not: 11 boxes stand in a row round the middle of the recorded stops.
The APPROXIMATE lane serves the older layouts. It leaves the road, runs parallel to the start straight past 11 boxes
and rejoins. Length, distance from the road and box positions are not the real ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from f1sim.track.model import Track

from .grid import CAR_LENGTH_M, start_line
from .real_pitlanes import RealLane, real_lane

TEAMS = 11
BOX_SPACING_M = 16.0
SPEED_LIMIT_KMH = 80.0  # FIA 2026 Sporting Regulations (issue 4); the Race Director may change it
# 60 km/h there (The Race, May 2025). That article also names Melbourne, but the cars recorded in its 2025 race
# drove 79 km/h through the whole lane (OpenF1) [M]. Zandvoort and Singapore were raised to 80 later in 2025.
SLOW_PIT_LANES_KMH: dict[str, float] = {"Monaco": 60.0}

# All ESTIMATES
ROAD_TO_LANE_M = 8.0    # road edge to the middle of the fast lane: verge, pit wall, half a lane
LANE_TO_BOX_M = 4.0     # middle of the fast lane to the middle of a box
BOX_TO_GARAGE_M = 4.0   # middle of a box to the garages: nothing else may be inside this
RAMP_M = 90.0           # entry and exit roads
MIN_RAMP_M = 60.0
END_MARGIN_M = 15.0     # limited zone before the first and after the last box
MAX_EXTRA_M = 60.0      # extra lane at each end where the straight has room
JOIN_FROM_EDGE_M = 1.5  # the lane starts this far inside the road edge
GRID_MIDDLE_M = 90.0    # the grid is about 180 m long, so its middle is this far behind the start line
STRAIGHTNESS = (1 / 400, 1 / 200, 1 / 100, 1 / 60)  # allowed curvature, strictest first
STEP_M = 1.0
JOIN_SAMPLES = 30
LEAST_FADE_M, MOST_FADE_M, CLEAR_OF_ROAD_M = 20.0, 90.0, 3.0  # [E]
NEAR_ROAD_M = 20.0      # a real lane this near the road's edge runs beside it; further away it cuts a corner
LEAP_M, LEAP_OVER_M = 3.0, 10.0  # a step along the road longer than the first is spread with this standard deviation
BESIDE_M = 50.0         # road this far past either end of the lane still counts as the road beside it


@dataclass(frozen=True, eq=False)
class PitLane:
    """Samples along the lane, `d` metres from the entry. Boxes are numbered in driving order."""
    side: int             # +1 left of the road, -1 right
    entry_s: float        # where the lane leaves the road
    exit_s: float         # where it has rejoined
    length: float
    speed_limit: float    # m/s, applies from limit_start to limit_end (metres along the lane)
    limit_start: float
    limit_end: float
    clearance: float      # metres from the garages to the nearest other road, negative = overlap.
                          # Never above about 50: the same road counts again 50 m past each end
    lap_length: float
    d: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray   # continuous, may go past +-pi
    track_s: np.ndarray   # place on the circuit beside each sample
    box_d: np.ndarray     # along the lane
    box_s: np.ndarray
    box_x: np.ndarray
    box_y: np.ndarray
    box_heading: np.ndarray
    tunnel: np.ndarray    # bool per sample: the lane runs under something there
    garage_side: int      # +1: boxes and garages left of the lane, -1 right. Not always away from the circuit (Monaco)
    fade: float           # metres over which a car moves from its line on the road to the lane
    real: bool = False    # False: the approximation

    def pose_at(self, d: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x, y, heading) in the fast lane, `d` metres after the entry. Stops at both ends."""
        return tuple(np.interp(d, self.d, v) for v in (self.x, self.y, self.heading))

    def track_s_at(self, d: np.ndarray | float) -> np.ndarray:
        """Arc length on the circuit beside the lane at `d`."""
        return np.interp(d, self.d, np.unwrap(self.track_s, period=self.lap_length)) % self.lap_length

    def box_pose(self, team: int) -> tuple[float, float, float]:
        """(x, y, heading) of a car standing in this team's box."""
        return float(self.box_x[team]), float(self.box_y[team]), float(self.box_heading[team])


def pit_lane(track: Track, side: str | None = None, boxes: int = TEAMS, box_spacing: float = BOX_SPACING_M,
             speed_limit_kmh: float | None = None) -> PitLane:
    """The real lane if it is known and not on the other side than `side`, else an approximate one.

    That one lies by default on the inside of the circuit, or on the other side if the inside is not clear.
    """
    if side not in (None, "left", "right"):
        raise ValueError(f"side must be 'left' or 'right', not {side!r}")
    known = real_lane(track)
    if known and side in (None, "left" if known.side > 0 else "right"):
        return _place_real(track, known, boxes, box_spacing, (speed_limit_kmh or known.limit_kmh) / 3.6)
    if speed_limit_kmh is None:
        speed_limit_kmh = SLOW_PIT_LANES_KMH.get(track.name, SPEED_LIMIT_KMH)
    if side:
        return _build(track, 1 if side == "left" else -1, boxes, box_spacing, speed_limit_kmh / 3.6)
    x, y = track.centre.T
    inside = 1 if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0 else -1
    for sign in (inside, -inside):
        lane = _build(track, sign, boxes, box_spacing, speed_limit_kmh / 3.6)
        if lane.clearance > 0:
            return lane
    raise ValueError(f"{track.name}: no side of the start straight is clear of other road")


def _build(track: Track, side: int, boxes: int, box_spacing: float, speed_limit: float) -> PitLane:
    row = (boxes - 1) * box_spacing
    start, flat, ramp = _placement(track, row + 2 * (END_MARGIN_M + CAR_LENGTH_M))
    along = np.linspace(0.0, flat + 2 * ramp, int(round((flat + 2 * ramp) / STEP_M)) + 1)
    s = start + along
    edge = np.array([track.widths_at(v)[0 if side < 0 else 1] for v in s])
    offset = edge.max() + ROAD_TO_LANE_M
    blend = _smooth(np.minimum(along, along[-1] - along) / ramp)
    # One fixed offset at each end, so that small steps in the road width do not bend the lane
    joins = [edge[:JOIN_SAMPLES].min(), edge[-JOIN_SAMPLES:].min()]
    join = np.where(along < ramp + flat / 2, *joins) - JOIN_FROM_EDGE_M
    lateral = join * (1 - blend) + offset * blend
    x, y = np.array([track.pose_at(v, side * w)[:2] for v, w in zip(s, lateral)]).T
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    heading = np.unwrap(np.arctan2(np.gradient(y, d), np.gradient(x, d)))
    box_s = start + ramp + (flat - row) / 2 + box_spacing * np.arange(boxes)
    box_x, box_y, box_heading = np.array(
        [track.pose_at(v, side * (offset + LANE_TO_BOX_M)) for v in box_s]).T
    garages = side * (lateral + (LANE_TO_BOX_M + BOX_TO_GARAGE_M) * blend)
    limit_start, limit_end = np.interp([ramp, ramp + flat], along, d)
    return PitLane(side=side, entry_s=float(s[0] % track.length), exit_s=float(s[-1] % track.length),
                   length=float(d[-1]), speed_limit=speed_limit, limit_start=float(limit_start),
                   limit_end=float(limit_end), clearance=_clearance(track, s, garages),
                   lap_length=track.length, d=d, x=x, y=y, heading=heading, track_s=s % track.length,
                   box_d=np.interp(box_s - start, along, d), box_s=box_s % track.length,
                   box_x=box_x, box_y=box_y, box_heading=box_heading, tunnel=np.zeros(len(d), dtype=bool), garage_side=side,
                   fade=float(limit_start))


def _place_real(track: Track, known: RealLane, boxes: int, box_spacing: float, speed_limit: float) -> PitLane:
    given = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(known.xy, axis=0).T))])
    d = np.linspace(0.0, given[-1], int(round(given[-1] / STEP_M)) + 1)
    x, y = (np.interp(d, given, known.xy[:, k]) for k in (0, 1))
    heading = np.unwrap(np.arctan2(np.gradient(y, d), np.gradient(x, d)))
    s = _beside(track, x, y)
    half, spare = (boxes - 1) * box_spacing / 2, END_MARGIN_M + CAR_LENGTH_M
    low, high = known.limit_start + half + spare, known.limit_end - half - spare
    if low > high:
        raise ValueError(f"{track.name}: {boxes} boxes do not fit between the limit lines")
    box_d = np.clip(known.boxes_middle, low, high) + box_spacing * np.arange(boxes) - half
    side = known.garage_side
    box_x, box_y, box_heading = (np.interp(box_d, d, v) for v in (x, y, heading))
    out_x, out_y = -side * np.sin(box_heading), side * np.cos(box_heading)
    garages = np.column_stack([v + out * (LANE_TO_BOX_M + BOX_TO_GARAGE_M) for v, out in ((box_x, out_x), (box_y, out_y))])
    return PitLane(side=known.side, entry_s=float(s[0] % track.length), exit_s=float(s[-1] % track.length), length=float(d[-1]),
                   speed_limit=speed_limit, limit_start=known.limit_start, limit_end=known.limit_end,
                   clearance=_gap(track, s[:1], garages), lap_length=track.length, d=d, x=x, y=y, heading=heading,
                   track_s=s % track.length, box_d=box_d, box_s=np.interp(box_d, d, s) % track.length,
                   box_x=box_x + out_x * LANE_TO_BOX_M, box_y=box_y + out_y * LANE_TO_BOX_M, box_heading=box_heading,
                   tunnel=np.interp(d, given, known.tunnel) > 0.5, garage_side=side, fade=_fade(track, d, x, y, s), real=True)


def _fade(track: Track, d: np.ndarray, x: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    """As long as the lane still lies against the road: after that there is grass between the two."""
    k = int(MOST_FADE_M / STEP_M)
    spots = [track.project(x[i], y[i], hint_s=s[i]) for i in range(0, min(k, len(d)), 2)]
    clear = [abs(p.lateral) - track.widths_at(p.s)[0 if p.lateral < 0 else 1] > CLEAR_OF_ROAD_M for p in spots]
    return float(np.clip(2 * clear.index(True) * STEP_M if any(clear) else MOST_FADE_M, LEAST_FADE_M, MOST_FADE_M))


def _beside(track: Track, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Place on the circuit beside each point, unwrapped. It never goes back.

    Where the lane cuts a corner the nearest road jumps from one leg to the other. There, and wherever the road is
    more than NEAR_ROAD_M away, the place is filled in evenly between the last and the next point beside the road.
    """
    first, last = (track.project(x[k], y[k]).s for k in (0, -1))
    along = (track.s - first) % track.length
    window = np.flatnonzero(along < (last - first) % track.length)
    window = window[np.argsort(along[window])]
    if not len(window):
        raise ValueError(f"{track.name}: the pit lane ends where it begins")
    away = np.hypot(x[:, None] - track.centre[window, 0], y[:, None] - track.centre[window, 1])
    nearest = window[away.argmin(axis=1)]
    ahead = np.einsum("ij,ij->i", np.column_stack([x, y]) - track.centre[nearest], track.tangent[nearest])
    way = np.clip(along[nearest] + ahead, 0.0, (last - first) % track.length)
    way[0], way[-1] = 0.0, (last - first) % track.length
    half = np.maximum(track.w_left, track.w_right)[nearest]
    sure = (away.min(axis=1) < half + NEAR_ROAD_M) & (np.abs(np.gradient(way)) < 1.5 * STEP_M)
    sure &= (way >= np.maximum.accumulate(way)) & (way <= np.minimum.accumulate(way[::-1])[::-1])
    sure[[0, -1]] = True
    at = np.arange(len(way))
    way = np.interp(at, at[sure], way[sure])
    if np.diff(way).max() > LEAP_M:  # beside a hairpin
        even = gaussian_filter1d(way, LEAP_OVER_M / STEP_M, mode="nearest")
        way = np.maximum.accumulate(even + np.interp(at, at[[0, -1]], (way - even)[[0, -1]]))
    return first + way


def _placement(track: Track, needed: float) -> tuple[float, float, float]:
    """(entry s, length of the straight part, ramp length), with the boxes beside the grid if possible."""
    line = start_line(track)
    for limit in STRAIGHTNESS:
        back, ahead = _straight(track, line, limit)
        ramp = min(RAMP_M, (back + ahead - needed) / 2)
        if ramp < MIN_RAMP_M:
            continue
        flat = min(needed + 2 * MAX_EXTRA_M, back + ahead - 2 * ramp)
        total = flat + 2 * ramp
        wanted = -GRID_MIDDLE_M - total / 2
        return line + min(max(wanted, -back), ahead - total), flat, ramp
    raise ValueError(f"{track.name}: the start straight is too short or too curved for a pit lane")


def _straight(track: Track, line: float, limit: float) -> tuple[float, float]:
    """Metres behind and ahead of the line until the road bends more than `limit`."""
    bends = track.s[np.abs(track.curvature) > limit]
    if not len(bends):
        return track.length / 2, track.length / 2
    return float(((line - bends) % track.length).min()), float(((bends - line) % track.length).min())


def _smooth(t: np.ndarray) -> np.ndarray:
    """0 to 1 with no jump in slope or curvature, so the ramp can be driven."""
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def _clearance(track: Track, s: np.ndarray, lateral: np.ndarray) -> float:
    """Gap between the outer side of the lane and every road that is not the one beside it."""
    return _gap(track, s, np.array([track.pose_at(v, w)[:2] for v, w in zip(s[::5], lateral[::5])]))


def _gap(track: Track, s: np.ndarray, outer: np.ndarray) -> float:
    """Metres from these points to the nearest road that is not beside the lane (between s[0] and s[-1])."""
    beside = (track.s - s[0] + BESIDE_M) % track.length < s[-1] - s[0] + 2 * BESIDE_M
    other = track.centre[~beside]
    half = np.maximum(track.w_left, track.w_right)[~beside]
    gaps = np.hypot(*(outer[:, None] - other[None]).transpose(2, 0, 1)) - half
    return float(gaps.min())
