"""Cars of very different speed: do not cross the road in front of a car that arrives soon, and see a slow one's way before it is there.

A lapped car that lets one by, or creeps to the pits on a flat tyre, used to steer back to the racing line without looking behind; at
40 m/s of difference the next car was there before it was across. And the quicker driver saw it as out of the way until it was within
reach (tools/lapping_study.py, docs/FEATURES.md "Lapping"). Both sides look at the time until they meet here, not at the distance.
"""
from __future__ import annotations

from bisect import bisect_left

import numpy as np

from .paths import LINE

IN_WAY_M = 2.3             # as in drivers.py
CROSS_S = 3.0              # a car that arrives sooner than this is let by before crossing its way: about 1.5 s to move over, and a margin [E]
QUICKER_MPS = 8.0          # by this much; with less the one behind can follow [E]
LOOK_M = 250.0             # further back nobody looks in the mirror [E]
CREEPS = 0.6               # share of the planned speed below which a car in trouble keeps off the racing line [E]
FLAT_MPS = 45.0            # m/s a driver on a flat tyre does not exceed: at 55 the car spins in a fast bend, full throttle or not [E]
SLOWS = 1.0                # 1/s: how firmly it comes down to that [E]
FLAT_BRAKES = 2.0          # m/s^2 of braking, on top of the drag, with which he comes down to it: with all he had he spun on the straight [E]
PIT_M = 150.0              # m before the pit entry from which a car that was called in crosses all the same [E]


class Closing:
    """`drivers`: a RaceDrivers. Asked per car, with `ahead`: m along the road to every other car, negative behind."""

    def __init__(self, drivers):
        self._d = drivers

    def arrives_in(self, c: int, o: int, back: float) -> float:
        """s until car o, `back` m behind, reaches car c at the speeds of now; inf when it hardly gains."""
        sim = self._d.race.sim
        quicker = sim.v[o] - sim.v[c]
        return max(back - sim.car.length, 0.0) / quicker if quicker > QUICKER_MPS else np.inf

    def stays(self, c: int, others: np.ndarray, ahead: np.ndarray, wanted: int) -> bool:
        """Whether car c should keep to its path for now: `wanted` would bring it into the way of a car that is almost there."""
        d = self._d
        sim, path = d.race.sim, d.expert.path
        if wanted == path[c] or (np.abs(ahead[others]) < sim.car.length + 1.0).any():
            return False
        if d.race.pits is not None and d.race.pits.speed_cap(c)[0] < PIT_M:
            return False
        for o in others:
            if not -LOOK_M < ahead[o] < 0 or self.arrives_in(c, o, -ahead[o]) > CROSS_S:
                continue
            places = sim.s[c] + sim.v[c] * np.linspace(0.3, CROSS_S, 5)
            its = d.paths.lateral(path[o], places)
            new = np.abs(d.paths.lateral(wanted, places) - its).min()
            if new < IN_WAY_M and new < np.abs(d.paths.lateral(path[c], places) - its).min():
                return True
        return False

    def meets(self, c: int, o: int, gap: float) -> bool:
        """Whether a much slower car o, `gap` m in front, will be in the way of c when c is there."""
        d = self._d
        sim, path = d.race.sim, d.expert.path
        quicker = sim.v[c] - sim.v[o]
        if quicker < QUICKER_MPS or gap < 0:
            return False
        if path[c] == path[o]:                          # on its way to the same path, perhaps from beside it
            return True
        places = sim.s[o] + max(sim.v[o], 0.0) * np.linspace(0.0, gap / quicker + 0.3, 5)
        return bool((np.abs(d.paths.lateral(path[c], places) - d.paths.lateral(path[o], places)) < IN_WAY_M).any())

    def nurses(self, c: int) -> float:
        """Highest acceleration of a car on a flat tyre, which its driver brings home slowly."""
        d = self._d
        if not d.race.trouble.flat[c] or d.race.trouble.broken_down[c]:
            return np.inf
        sim = d.race.sim
        rolls = float(sim.car.drag_force(max(sim.v[c], 1.0)) / sim.car.mass)
        return max(SLOWS * (FLAT_MPS - float(sim.v[c])), -rolls - FLAT_BRAKES)

    def creeps(self, c: int) -> bool:
        """A car in trouble that is far slower than its plan."""
        d = self._d
        trouble = d.race.trouble
        if not trouble.flat[c] or trouble.broken_down[c]:
            return False
        expert, sim = d.expert, d.race.sim
        here = bisect_left(expert.stations[LINE], sim.s[c]) % expert._n[LINE]
        return bool(sim.v[c] < CREEPS * expert._speeds[0][LINE, here])
