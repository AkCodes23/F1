"""Three ways round a circuit: the racing line, and the best line inside each half of the road.

Two cars side by side each drive their own half, so they have room and know how fast that half can be driven.
Every path also has speed plans for less grip, because a car close behind another loses downforce.
With `fast` the racing line is the one of least lap time (see sim/expert.py); the two halves stay as they are.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from f1sim.sim.expert import MARGIN, Plan, plan_for
from f1sim.sim.practice import World
from f1sim.track.line import racing_line
from f1sim.track.road import load_road

LINE, LEFT, RIGHT = 0, 1, 2
GRIP_LEVELS = (MARGIN, 0.86, 0.72, 0.58)  # share of the car's own grip
WET_LEVELS = (*GRIP_LEVELS, 0.46, 0.34, 0.22)
HALF_MARGIN_M = 1.3    # car's middle to the middle of the road and to the white line
STEP_M = 2.0


class Paths:
    """`plans[level][path]`; `lateral` tells where a path runs across the road."""

    def __init__(self, name: str, car, levels: tuple[float, ...] = GRIP_LEVELS, fast: bool = False, world: World = World()):
        road = load_road(name, car)
        track = road.track
        middle = 0.5 * (track.w_left - track.w_right)
        halves = [replace(track, w_right=-middle), replace(track, w_left=middle)]
        beside = [racing_line(half, HALF_MARGIN_M) for half in halves]
        self.plans = [[plan_for(name, car, margin, fast, world)] + [Plan(name, car, margin, line, fast) for line in beside]
                      for margin in levels]
        lines = [plan.line for plan in self.plans[0]]
        self.length = track.length
        self._s = np.arange(0.0, track.length, STEP_M)
        self._lateral = []
        for line in lines:  # a half was solved against its own edges, but its offsets count from the centreline
            order = np.argsort(line.station_s)
            self._lateral.append(np.interp(self._s, line.station_s[order], line.offset[order], period=track.length))
        self._lateral = np.array(self._lateral)

    def lateral(self, path, s) -> np.ndarray:
        """Metres left of the centreline of `path` at arc length `s`."""
        if isinstance(s, float):  # one place: the same sum without the cost of an array
            return self._lateral[path, int(s % self.length / STEP_M) % len(self._s)]
        return self._lateral[path, (np.asarray(s) % self.length / STEP_M).astype(int) % len(self._s)]


@lru_cache(maxsize=8)
def paths_for(name: str, car, levels: tuple[float, ...] = GRIP_LEVELS, fast: bool = False, world: World = World()) -> Paths:
    return Paths(name, car, levels, fast, world)
