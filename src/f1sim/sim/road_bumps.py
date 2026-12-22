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
PEAK = 2.29                                   # highest point of the waves, over their rms
EDGE_M = 10.0                                 # length in which a bumpy place begins and ends [E]
LEAST_REST = 0.3                              # the road between such places keeps this share of its roughness at least [E]


@njit(cache=True)
def road_bump(place, lap, size):
    """Height of the road's bumps. Whole waves per lap, so that the start line is no step."""
    total = 0.0
    for k in range(len(WAVE_M)):
        turns = max(np.floor(lap / WAVE_M[k] + 0.5), 1.0)
        total += WAVE_SIZE[k] * np.sin(2 * np.pi * turns * place / lap + WAVE_START[k])
    return size * total


def sizes_along(at, size, places) -> np.ndarray:
    """m rms at each point. The whole lap keeps `size` (m rms) as long as the named places leave enough for the rest."""
    here = np.zeros(len(at))
    for start, end, height in places:
        inside = np.clip(np.minimum(at - start, end - at) / EDGE_M, 0, 1)
        here = np.maximum(here, height / PEAK * 0.5 * (1 - np.cos(np.pi * inside)))
    left = (size**2 - np.mean(here**2)) / max(np.mean(here == 0), 1e-9)
    return np.maximum(here, max(np.sqrt(max(left, 0.0)), LEAST_REST * size))


def bump_table(laps, sizes, places=None) -> np.ndarray:
    """Heights in m, a row per circuit; its first point follows the last one again. `sizes`: m rms. `places`: per circuit
    (from, to, height) in m, where the road is rougher than elsewhere."""
    points = [int(np.ceil(lap / POINT_M)) if size > 0 else 1 for lap, size in zip(laps, sizes)]
    table = np.zeros((len(points), max(points) + 1))
    for row, lap, size, n in zip(table, laps, sizes, points):
        row[: n + 1] = [road_bump(lap * i / n, lap, size) for i in range(n + 1)] if size > 0 else 0.0
    for k, known in enumerate(places or ()):
        if known and sizes[k] > 0:
            at = np.arange(points[k] + 1) * laps[k] / points[k]
            table[k, : len(at)] *= sizes_along(at % laps[k], sizes[k], known) / sizes[k]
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
