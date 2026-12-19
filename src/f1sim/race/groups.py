"""Sorts cars by race so that the pairwise loops only compare cars in the same race."""
from __future__ import annotations

import numpy as np
from numba import njit


def check_race(race: np.ndarray) -> np.ndarray:
    race = np.asarray(race, dtype=np.int64)
    if len(race) and race.min() < 0:
        raise ValueError("race numbers must be 0 or higher")
    return race


@njit(cache=True)
def group(race, active):
    """Active cars sorted by race, and where each race starts in that list."""
    starts = np.zeros((race.max() + 2) if len(race) else 1, dtype=np.int64)
    for c in range(len(race)):
        if active[c]:
            starts[race[c] + 1] += 1
    for r in range(1, len(starts)):
        starts[r] += starts[r - 1]
    fill = starts.copy()
    cars = np.empty(starts[-1], dtype=np.int64)
    for c in range(len(race)):
        if active[c]:
            cars[fill[race[c]]] = c
            fill[race[c]] += 1
    return cars, starts


@njit(cache=True)
def wrapped_gap(s_from, s_to, length):
    """Shortest signed distance along the lap, positive when `s_to` is ahead. Both within one lap."""
    gap = s_to - s_from
    if gap > 0.5 * length:
        return gap - length
    return gap + length if gap < -0.5 * length else gap
