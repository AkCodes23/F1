"""Race order, gaps, overtakes and the one-second rule at detection lines.

`distance` is the total distance in metres since the finish line at the start of lap 1, so it is
negative for a car that starts behind the line. It must not wrap. (In BatchSim: start + travelled.)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from .groups import check_race, group

SLOWEST_FOR_GAP = 5.0  # m/s, so that the time gap to a stopped car stays finite


class RaceOrder(NamedTuple):
    position: np.ndarray      # 1 = leader, 0 = not active
    laps: np.ndarray          # completed laps
    gap_ahead: np.ndarray     # metres to the next car up the order, inf for the leader
    gap_leader: np.ndarray    # metres to the leader
    gap_ahead_s: np.ndarray   # seconds: the same gaps at the car's own current speed (approximate)
    gap_leader_s: np.ndarray


def race_order(distance: np.ndarray, speed: np.ndarray, race: np.ndarray, active: np.ndarray,
               lap_length: np.ndarray) -> RaceOrder:
    """Order by total distance. For exact time gaps use DetectionLines.gap."""
    distance = np.asarray(distance, dtype=np.float64)
    position, ahead, leader = _order(distance, check_race(race), np.asarray(active, dtype=np.bool_))
    laps = np.maximum(0, np.floor(distance / lap_length)).astype(np.int64)
    pace = np.maximum(np.asarray(speed, dtype=np.float64), SLOWEST_FOR_GAP)
    return RaceOrder(position, laps, ahead, leader, ahead / pace, leader / pace)


@njit(cache=True)
def _order(distance, race, active):
    position = np.zeros(len(race), dtype=np.int64)
    ahead, leader = np.full(len(race), np.inf), np.zeros(len(race))
    cars, starts = group(race, active)
    for r in range(len(starts) - 1):
        row = cars[starts[r]:starts[r + 1]]
        for i in range(1, len(row)):  # insertion sort: the fields are small
            c, k = row[i], i
            while k > 0 and distance[row[k - 1]] < distance[c]:
                row[k] = row[k - 1]
                k -= 1
            row[k] = c
        for i in range(len(row)):
            position[row[i]] = i + 1
            leader[row[i]] = distance[row[0]] - distance[row[i]]
            if i:
                ahead[row[i]] = distance[row[i - 1]] - distance[row[i]]
    return position, ahead, leader


def count_overtakes(before: np.ndarray, after: np.ndarray, race: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(passes made, times passed) per car between two `position` arrays.

    Places gained because a car retired, and passing a lapped car, do not count.
    """
    return _overtakes(np.asarray(before, dtype=np.int64), np.asarray(after, dtype=np.int64), check_race(race))


@njit(cache=True)
def _overtakes(before, after, race):
    made, lost = np.zeros(len(race), dtype=np.int64), np.zeros(len(race), dtype=np.int64)
    cars, starts = group(race, (before > 0) & (after > 0))
    for r in range(len(starts) - 1):
        row = cars[starts[r]:starts[r + 1]]
        for a in row:
            for b in row:
                if before[a] > before[b] and after[a] < after[b]:
                    made[a] += 1
                    lost[b] += 1
    return made, lost


class DetectionLines:
    """The one-second rule: DRS up to 2025, Override Mode from 2026 (Sporting Regulations B7.2).

    A car is eligible from a detection line until its next crossing of that line if it crossed less
    than `limit` seconds after another car of its race. Any car counts, also a lapped one.
    `eligible` and `gap` (seconds to the last car over the line) have the shape (cars, lines).
    Where the car may then use it (the zone) is up to the caller.
    """

    def __init__(self, line_s: np.ndarray, lap_length: np.ndarray, limit: float = 1.0, min_laps: int = 1) -> None:
        """`line_s`: (cars, lines), NaN where a circuit has fewer lines. `min_laps`: completed laps
        before a car can be eligible; 1 for the last DRS seasons, 0 for the 2026 rule."""
        self.line_s = np.array(line_s, dtype=np.float64)
        self.lap_length = np.array(lap_length, dtype=np.float64)
        if self.line_s.ndim != 2 or len(self.line_s) != len(self.lap_length):
            raise ValueError("line_s must have one row per car")
        self.limit, self.min_laps = limit, min_laps
        self.crossed_at = np.full(self.line_s.shape, -np.inf)
        self.gap = np.full(self.line_s.shape, np.inf)
        self.eligible = np.zeros(self.line_s.shape, dtype=bool)

    def reset(self, cars: np.ndarray) -> None:
        """Forget these cars (mask or indices). Reset a whole race together when its clock restarts."""
        self.crossed_at[cars], self.gap[cars], self.eligible[cars] = -np.inf, np.inf, False

    def update(self, before: np.ndarray, after: np.ndarray, t: np.ndarray, dt: float, race: np.ndarray,
               active: np.ndarray) -> np.ndarray:
        """Process one step from distance `before` (at time `t`) to `after`. Returns a copy of `eligible`."""
        a = [np.asarray(v, dtype=np.float64) for v in (before, after, t)]
        _detect(*a, dt, check_race(race), np.asarray(active, dtype=np.bool_), self.line_s, self.lap_length,
                self.limit, self.min_laps, self.crossed_at, self.gap, self.eligible)
        return self.eligible.copy()


@njit(cache=True)
def _detect(before, after, t, dt, race, active, line_s, lap_length, limit, min_laps, crossed_at, gap, eligible):
    cars, starts = group(race, active)
    crossed = np.zeros(line_s.shape, dtype=np.bool_)
    for c in cars:
        for p in range(line_s.shape[1]):
            if not after[c] > before[c] or np.isnan(line_s[c, p]):
                continue
            lap = np.floor((after[c] - line_s[c, p]) / lap_length[c])
            line = line_s[c, p] + lap * lap_length[c]
            if before[c] < line <= after[c]:
                crossed[c, p] = True
                crossed_at[c, p] = t[c] + dt * (line - before[c]) / (after[c] - before[c])
    for r in range(len(starts) - 1):
        row = cars[starts[r]:starts[r + 1]]
        for c in row:
            for p in range(line_s.shape[1]):
                if not crossed[c, p]:
                    continue
                gap[c, p] = np.inf
                for other in row:
                    behind = crossed_at[c, p] - crossed_at[other, p]
                    if behind > 0:
                        gap[c, p] = min(gap[c, p], behind)
                eligible[c, p] = gap[c, p] < limit and after[c] >= min_laps * lap_length[c]
