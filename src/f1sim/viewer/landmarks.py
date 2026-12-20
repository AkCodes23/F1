"""Large things beyond the barriers that give a circuit its character: dunes or knolls, and a stadium. Pure numpy.

Invented like the rest of the scenery: no shape or place of a real building.
"""
from __future__ import annotations

import numpy as np

from f1sim.track.mesh import MeshData

from .shapes import EMPTY, faceted, merge

MOUND_M = (11.0, 30.0)               # half length; the width is half to most of that
MOUND_HEIGHT = (0.16, 0.30)          # share of the half length
MOUND_FROM_ROAD_M, MOUND_UP_TO_M = 22.0, 170.0   # from the road's edge to the foot, and to the middle
PROFILE = ((1.0, -0.06), (0.72, 0.42), (0.36, 0.86), (0.0, 1.0))   # (share of the radius, share of the height)
SIDES = 10
ARENA_M, ARENA_HIGH_M, ARENA_SIDES = (120.0, 95.0), 34.0, 40       # half axes outside
ARENA_FROM_ROAD_M = 25.0
BOWL = ((1.0, 0.0, (0.80, 0.82, 0.86)), (1.0, 0.22, (0.30, 0.40, 0.50)), (1.0, 0.36, (0.80, 0.82, 0.86)),
        (1.0, 0.50, (0.30, 0.40, 0.50)), (1.0, 0.64, (0.88, 0.89, 0.92)), (1.06, 1.0, (0.95, 0.96, 0.97)),   # (radius, height,
        (0.72, 1.06, (0.55, 0.58, 0.64)), (0.74, 0.82, (0.72, 0.30, 0.28)), (0.45, 0.06, (0.25, 0.48, 0.22)), (0.0, 0.06, None))  # colour up to the next)


def landmarks(track, site, theme, rng) -> tuple[MeshData, np.ndarray]:
    """(mesh on flat ground, foot of every vertex). Takes its ground on `site` before houses and trees do."""
    made = ([_arena(track, site)] if theme.arena else []) + (_mounds(track, site, theme, rng) if theme.mounds else [])
    made = [pair for pair in made if len(pair[0].vertices)]
    if not made:
        return EMPTY, np.zeros((0, 2))
    return merge([mesh for mesh, _ in made]), np.vstack([np.tile(foot, (len(mesh.vertices), 1)) for mesh, foot in made])


def _solid(rings: np.ndarray, colours) -> MeshData:
    """(K, S, 3) rings of points joined by facets, one colour (or one each) between two rings."""
    low, high = rings[:-1], rings[1:]
    beside = lambda ring: np.roll(ring, -1, axis=1)
    triangles = np.stack([np.stack([low, beside(low), high], axis=2), np.stack([beside(low), beside(high), high], axis=2)], axis=2)
    sides = rings.shape[1]
    rgb = np.repeat(np.broadcast_to(np.atleast_2d(colours), (len(low), 3)), 2 * sides, axis=0)
    return faceted(triangles.reshape(-1, 3, 3), rgb)


def _mounds(track, site, theme, rng) -> list[tuple[MeshData, np.ndarray]]:
    made = []
    for _ in range(theme.mounds * 6):
        if len(made) == theme.mounds:
            break
        long = rng.uniform(*MOUND_M)
        wide, high, turn = long * rng.uniform(0.5, 0.85), long * rng.uniform(*MOUND_HEIGHT), rng.uniform(0, np.pi)
        k, side = rng.integers(len(track.s)), rng.choice((-1, 1))
        spot = track.centre[k] + side * track.normal[k] * rng.uniform(MOUND_FROM_ROAD_M + long, MOUND_UP_TO_M)
        if not site.claim(spot, long * 0.8, MOUND_FROM_ROAD_M + long):
            continue
        a = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
        uneven = rng.uniform(0.82, 1.0, SIDES)
        along, across = np.cos(a) * uneven * long, np.sin(a) * uneven * wide
        x, y = along * np.cos(turn) - across * np.sin(turn), along * np.sin(turn) + across * np.cos(turn)
        rings = np.array([np.column_stack([spot[0] + x * r, np.full(SIDES, h * high), spot[1] + y * r]) for r, h in PROFILE])
        made.append((_solid(rings, np.array(theme.mound_colour) * rng.uniform(0.9, 1.1)), spot))
    return made


def _arena(track, site) -> tuple[MeshData, np.ndarray]:
    """On the free ground that is nearest to the middle of the circuit; nothing where none is found."""
    low, high = track.centre.min(axis=0) - 500, track.centre.max(axis=0) + 500
    spots = np.stack(np.meshgrid(*[np.arange(a, b, 20.0) for a, b in zip(low, high)]), axis=-1).reshape(-1, 2)
    radius = max(ARENA_M) * 1.06
    spots = spots[(site.gap(spots) > radius + ARENA_FROM_ROAD_M) & site.free(spots, radius)]
    if not len(spots):
        return EMPTY, np.zeros(2)
    spot = spots[np.hypot(*(spots - track.centre.mean(axis=0)).T).argmin()]
    site.reserve(np.array([[*spot, radius]]))
    a = np.linspace(0, 2 * np.pi, ARENA_SIDES, endpoint=False)
    rings = np.array([np.column_stack([spot[0] + np.cos(a) * ARENA_M[0] * r, np.full(ARENA_SIDES, h * ARENA_HIGH_M),
                                       spot[1] + np.sin(a) * ARENA_M[1] * r]) for r, h, _ in BOWL])
    return _solid(rings, np.array([rgb for _, _, rgb in BOWL[:-1]])), spot
