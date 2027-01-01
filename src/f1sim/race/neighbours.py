"""What a driver sees of the other cars, as a fixed-size table."""
from __future__ import annotations

import numpy as np
from numba import njit

from .groups import check_race, group, wrapped_gap

FEATURES = 5  # metres ahead, metres to the left, speed difference ahead, speed difference left, present


def nearest_cars(x: np.ndarray, y: np.ndarray, heading: np.ndarray, vx: np.ndarray, vy: np.ndarray,
                 s: np.ndarray, race: np.ndarray, active: np.ndarray, lap_length: np.ndarray, k: int = 3,
                 max_range: float = 200.0, seen: tuple[np.ndarray, ...] | None = None) -> np.ndarray:
    """float32 (cars, 2k, FEATURES): first the k nearest cars ahead, then the k nearest behind, nearest first.

    Positions and velocities (other car minus own) are in the car's own frame: forward, left.
    Ahead or behind, and nearest, go by distance along the road, so lapped cars count and cars on
    another road do not. Empty places are all zeros. Exactly level: the lower index is ahead.
    `seen`: x, y, heading, vx and vy of every car as the others see it, if that is not how it is (reaction.py).
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    s = np.asarray(s) % lap_length
    a = [np.asarray(v, dtype=np.float64) for v in (x, y, heading, vx, vy, s, lap_length)]
    theirs = a[:5] if seen is None else [np.asarray(v, dtype=np.float64) for v in seen]
    return _nearest(*a, *theirs, check_race(race), np.asarray(active, dtype=np.bool_), k, max_range)


@njit(cache=True)
def _nearest(x, y, heading, vx, vy, s, lap_length, x2, y2, heading2, vx2, vy2, race, active, k, max_range):
    out = np.zeros((len(x), 2 * k, FEATURES), dtype=np.float32)
    cos, sin = np.cos(heading), np.sin(heading)
    wx, wy = vx * cos - vy * sin, vx * sin + vy * cos
    cos2, sin2 = np.cos(heading2), np.sin(heading2)
    wx2, wy2 = vx2 * cos2 - vy2 * sin2, vx2 * sin2 + vy2 * cos2
    cars, starts = group(race, active)
    found, distance = np.empty(2 * k, dtype=np.int64), np.empty(2 * k)
    for r in range(len(starts) - 1):
        same = cars[starts[r]:starts[r + 1]]
        for a in same:
            _pick(a, same, s, lap_length[a], k, max_range, found, distance)
            for i in range(2 * k):
                b = found[i]
                if b < 0:
                    continue
                dx, dy, du, dv = x2[b] - x[a], y2[b] - y[a], wx2[b] - wx[a], wy2[b] - wy[a]
                out[a, i, 0], out[a, i, 1] = dx * cos[a] + dy * sin[a], dy * cos[a] - dx * sin[a]
                out[a, i, 2], out[a, i, 3] = du * cos[a] + dv * sin[a], dv * cos[a] - du * sin[a]
                out[a, i, 4] = 1.0
    return out


@njit(cache=True)
def _pick(a, same, s, length, k, max_range, found, distance):
    """Fill `found` with the nearest cars, -1 where there is none."""
    found[:] = -1
    distance[:] = max_range
    for b in same:
        if b == a:
            continue
        gap = wrapped_gap(s[a], s[b], length)
        first = 0 if gap > 0 or (gap == 0 and b < a) else k
        gap, i = abs(gap), first + k - 1
        if gap >= distance[i]:
            continue
        while i > first and distance[i - 1] > gap:
            distance[i], found[i] = distance[i - 1], found[i - 1]
            i -= 1
        distance[i], found[i] = gap, b
