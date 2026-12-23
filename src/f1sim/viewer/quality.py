"""How much work the picture may be: low, medium or high. No graphics library here.

Low is for a laptop without a graphics card of its own: no shadow maps, no second pass over the picture, coarser cars nearer
by. What each level costs on a real graphics card is not measured (docs/FEATURES.md); every number is [E].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quality:
    name: str
    materials: int          # 0 plain, 1 with fine grain, 2 with everything
    car_shadows: int        # points along a side of the map of the cars' shadows, 0 for none
    sun_shadows: int        # the same for trees and buildings
    samples: int            # of anti-aliasing for each point of the picture
    glow: bool              # light spills over from lamps and bright paint, in a second pass
    car_detail: float       # distances at which cars get coarser, as a share of those in cars.py
    trees: float            # share of the trees that is drawn
    particles: int          # most puffs of smoke, and most sparks

    def __post_init__(self):
        if self.materials not in (0, 1, 2) or self.samples not in (0, 2, 4, 8) or self.particles < 0:
            raise ValueError("materials 0 to 2, samples 0, 2, 4 or 8, particles not below 0")
        if not (0 < self.trees <= 1 and self.car_detail > 0):
            raise ValueError("a share of the trees above 0 and up to 1, and a detail above 0")
        if any(size and (size < 256 or not np.log2(size).is_integer()) for size in (self.car_shadows, self.sun_shadows)):
            raise ValueError("maps of shadows need a power of two of at least 256 points")


LEVELS = {level.name: level for level in (
    Quality("low", 0, 0, 0, 0, False, 0.45, 0.5, 64),
    Quality("medium", 1, 1024, 1024, 2, True, 0.75, 1.0, 160),
    Quality("high", 2, 2048, 2048, 4, True, 1.0, 1.0, 320))}
STANDARD = "medium"
_chosen = LEVELS[STANDARD]


def current() -> Quality:
    return _chosen


def choose(name: str) -> Quality:
    """For everything drawn from now on."""
    global _chosen
    if name not in LEVELS:
        raise ValueError(f"no quality {name!r}; there are {', '.join(LEVELS)}")
    _chosen = LEVELS[name]
    return _chosen


def after(name: str) -> str:
    names = list(LEVELS)
    return names[(names.index(name) + 1) % len(names)]
