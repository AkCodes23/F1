"""Height of the road's bumps along a lap, for Ride: three waves, sizes in proportion to length as in ISO 8608 (waviness 2) [R].

Ride needs it 22 times per car and step, so it reads a table with a point every POINT_M and draws straight lines between them.
"""
from __future__ import annotations

import numpy as np
from numba import njit

WAVE_M = np.array([23.0, 11.0, 6.0])          # [E]
WAVE_START = np.array([0.3, 2.1, 4.4])        # rad, arbitrary but fixed, so that every lap is the same
WAVE_SIZE = WAVE_M * np.sqrt(2 / np.sum(WAVE_M**2))  # rms of the sum is 1
POINT_M = 0.25


@njit(cache=True)
def road_bump(place, lap, size):
    """Height of the road's bumps. Whole waves per lap, so that the start line is no step."""
    total = 0.0
    for k in range(len(WAVE_M)):
        turns = max(np.floor(lap / WAVE_M[k] + 0.5), 1.0)
        total += WAVE_SIZE[k] * np.sin(2 * np.pi * turns * place / lap + WAVE_START[k])
    return size * total


def bump_table(laps, sizes) -> np.ndarray:
    """Heights in m, a row per circuit; its first point follows the last one again. `sizes`: m rms."""
    points = [int(np.ceil(lap / POINT_M)) if size > 0 else 1 for lap, size in zip(laps, sizes)]
    table = np.zeros((len(points), max(points) + 1))
    for row, lap, size, n in zip(table, laps, sizes, points):
        row[: n + 1] = [road_bump(lap * i / n, lap, size) for i in range(n + 1)] if size > 0 else 0.0
    return table


@njit(cache=True)
def bump_at(row, place, lap):
    """`place`: m, at most one lap before the start line or beyond the end."""
    if place < 0:
        place += lap
    elif place >= lap:
        place -= lap
    at = place / lap * np.ceil(lap / POINT_M)
    i = int(at)
    return row[i] + (row[i + 1] - row[i]) * (at - i)
