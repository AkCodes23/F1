"""APPROXIMATE pit lane beside the start straight.

The circuit data has no pit lanes. This makes a plausible one: it leaves the road, runs parallel to
it past 11 boxes and rejoins. Length, distance from the road and box positions are not the real ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1sim.track.model import Track

from .grid import CAR_LENGTH_M, start_line

TEAMS = 11
BOX_SPACING_M = 16.0
SPEED_LIMIT_KMH = 80.0  # FIA 2026 Sporting Regulations (issue 4); the Race Director may change it
# 60 km/h at these (The Race, May 2025). Zandvoort and Singapore were raised to 80 later in 2025.
SLOW_PIT_LANES_KMH: dict[str, float] = {"Monaco": 60.0, "Melbourne": 60.0}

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
    """Build the lane. By default on the inside of the circuit, or the other side if that is not clear."""
    if side not in (None, "left", "right"):
        raise ValueError(f"side must be 'left' or 'right', not {side!r}")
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
                   box_x=box_x, box_y=box_y, box_heading=box_heading)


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
    outer = np.array([track.pose_at(v, w)[:2] for v, w in zip(s[::5], lateral[::5])])
    beside = (track.s - s[0] + 50.0) % track.length < s[-1] - s[0] + 100.0
    other = track.centre[~beside]
    half = np.maximum(track.w_left, track.w_right)[~beside]
    gaps = np.hypot(*(outer[:, None] - other[None]).transpose(2, 0, 1)) - half
    return float(gaps.min())
