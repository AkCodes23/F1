"""Floodlight masts along a circuit that races in the dark, and the pools of light under them. Pure numpy.

Invented like the rest of the scenery: real circuits have their masts elsewhere. Spacing and height are [E].
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.track.mesh import MeshData

from .shapes import EMPTY, at, boxes, merge

EVERY_M, HIGH_M, ARM_M = 48.0, 13.0, 3.0
BEHIND_FENCE_M = 1.6
STEEL = (0.42, 0.44, 0.47)
LAMPS = 4                     # in a row on every arm
POOL_M = 17.0                 # half width of the pool of light under a mast


class Masts(NamedTuple):
    steel: MeshData
    lamps: MeshData
    feet: np.ndarray          # (N, 2) where they stand


NONE = Masts(EMPTY, EMPTY, np.zeros((0, 2)))


def masts(track, sides, clear) -> Masts:
    """`sides`: of trackside.py, left then right. `clear`: whether (N, 2) points are free for a mast. They stand in turns
    on the left and on the right."""
    step = max(1, round(EVERY_M / (track.length / len(track.s))))
    feet, ways, along = [], [], []
    for k, i in enumerate(range(step // 2, len(track.s), step)):
        for side in (sides[k % 2], sides[1 - k % 2]):       # the other side where this one has no room
            foot = side.edge[i] + side.out[i] * (side.away[i] + BEHIND_FENCE_M)
            if side.keep[i] and side.away[i] < 60 and clear(foot[None])[0]:
                feet.append(foot)
                ways.append(-side.out[i])
                along.append(track.tangent[i])
                break
    if not feet:
        return NONE
    feet, ways, along = np.array(feet), np.array(ways), np.array(along)
    heads = feet + ways * ARM_M
    steel = [boxes(at(feet, 0.0), along, (0.30, HIGH_M, 0.30), STEEL), boxes(at(feet + ways * ARM_M / 2, HIGH_M - 0.25), ways, (ARM_M, 0.25, 0.25), STEEL),
             boxes(at(heads, HIGH_M - 0.1), along, (5.0, 0.55, 0.30), (0.20, 0.21, 0.23))]
    spots = np.vstack([heads + along * (k - (LAMPS - 1) / 2) * 1.2 + ways * 0.22 for k in range(LAMPS)])
    lamps = boxes(at(spots, HIGH_M - 0.06), np.tile(along, (LAMPS, 1)), (0.95, 0.46, 0.22), (1.0, 1.0, 1.0))
    return Masts(merge(steel), lamps, feet)


def feet_of(made: Masts) -> tuple[np.ndarray, np.ndarray]:
    """Which foot every vertex of the steel, and of the lamps, belongs to."""
    n = len(made.feet)
    if not n:
        return made.feet, made.feet
    one = np.tile(np.repeat(made.feet, 4, axis=0), (5, 1))        # boxes() goes face by face, mast by mast
    lamp = np.tile(np.repeat(np.tile(made.feet, (LAMPS, 1)), 4, axis=0), (5, 1))
    return np.tile(one, (3, 1)), lamp


def pools(heads: np.ndarray, points: np.ndarray) -> np.ndarray:
    """0..1, how close these places are to the nearest lamps."""
    if not len(heads):
        return np.ones(len(points))
    from scipy.spatial import cKDTree
    away, _ = cKDTree(heads).query(points)
    return np.exp(-(away / POOL_M) ** 2)
