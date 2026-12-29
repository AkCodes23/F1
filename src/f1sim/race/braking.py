"""Following into a braking zone: be slow enough now to stop behind the car ahead, however hard it brakes.

Following by time (overtaking.follow) makes a driver who is late catch up, up to 1.8 times the leader's speed there. On a
straight that is right; before a corner it brings the driver to the braking point faster than the car ahead was, with no
more brakes than it had. The check that follows (`closing**2 > brakes * gap`) then comes when the car behind would need
the leader's braking and half its own on top, more than the car has: on the calibrated car it asked for up to 110 m/s^2
and got 30. Here a driver looks ahead instead. The car in front will brake to the speed of the coming corner, at most
as hard as its tyres allow. From that the distance it still covers follows, and so the speed the car behind may have now
to reach the same corner speed behind it with a share of its own brakes, less the downforce lost in the leader's air.
"""
from __future__ import annotations

from bisect import bisect_left
from math import sqrt

import numba as nb
import numpy as np

from f1sim.car.dynamic import AIR_DENSITY
from f1sim.sim.dynamics import COND, FORCE

OWN_BRAKES = 0.85          # share of its own braking that a driver counts on to stay behind [E]
LOOK_PAST_M = 20.0         # m past the end of the braking zone in which the corner's slowest point is looked for
MOST_TURNING = 0.9         # share of the grip in turning that a driver reckons with at most when he brakes [E]
UNSURE = 0.025             # share of the braking distance by which a driver misjudges where two cars end up [E]
HOLD = 2.5                 # 1/s: how firmly a speed above the safe one is taken away [E]


@nb.njit(cache=True)
def slowest(under: np.ndarray, over: np.ndarray, share: float, first: int, count: int, n: int) -> float:
    """Smallest value from station `first` on over `count` stations of a closed lap of `n`, `share` of the way between two tables."""
    low = np.inf
    for i in range(first, first + count):
        a = under[i % n]
        low = min(low, a + share * (over[i % n] - a))
    return low


@nb.njit(cache=True)
def sharpest(bend: np.ndarray, first: int, count: int, n: int) -> float:
    """Sharpest bend (1/m, without its sign) over `count` stations from `first` on."""
    most = 0.0
    for i in range(first, first + count):
        most = max(most, abs(bend[i % n]))
    return most


class BrakingRoom:
    """For a car behind another: the highest acceleration that leaves room to brake behind it for the next corner."""

    def __init__(self, race, expert, corners, gap_s: float):
        self._race, self._expert, self._corners, self._gap_s = race, expert, corners, gap_s

    def most(self, c: int, o: int, gap: float, felt: np.ndarray, drives_on: float | None = None) -> float:
        """`drives_on`: share of the corner's speed that the car ahead is sure to go on with after it. `gap`: metres nose to tail less the distance kept at a standstill. `felt`: grip share each driver counts on."""
        sim = self._race.sim
        v, v_lead = max(sim.v[c], 0.0), max(sim.v[o], 0.0)
        to_braking, _ = self._corners.ahead_of(sim.s[o])
        reach = to_braking + self._corners.braking_m(sim.s[o]) + LOOK_PAST_M
        corner = min(self._slowest(o, reach), v_lead)
        mean = lambda a: max(0.5 * (a + corner), 1.0)
        theirs = felt[o] * float(sim.car._at("stop", mean(v_lead)))
        mine = OWN_BRAKES * felt[c] * float(sim.car._at("stop", mean(v))) * self._in_wake(c, mean(v))
        if drives_on is not None:
            mine *= self.left_by_turning(c, felt[c])
        travels = to_braking + (v_lead**2 - corner**2) / (2 * max(theirs, 1.0))
        room = gap - self._gap_s * v + travels - (0.0 if drives_on is None else UNSURE * travels)
        drives_on = drives_on or 0.0
        # Braking for longer than the car ahead, it finds the place where that car reached the corner's speed free: it has driven on.
        takes = to_braking / max(v_lead, 1.0) + (v_lead - corner) / max(theirs, 1.0)
        held, free = (1 - drives_on) * corner, room - drives_on * corner * takes
        safe = max(sqrt(corner**2 + 2 * mine * max(room, 0.0)), corner - held + sqrt(held**2 + 2 * mine * max(free, 0.0)))
        return np.inf if v <= safe else HOLD * (safe - v)

    def left_by_turning(self, c: int, felt: float) -> float:
        """Share of the brakes left by the bend that the car is in: in a long corner that slows it all the way there is little."""
        sim = self._race.sim
        used = abs(sim.force[c, FORCE["ay"]]) / max(felt * float(sim.car.grip(max(sim.v[c], 1.0))), 1.0)
        return sqrt(1.0 - min(used, MOST_TURNING) ** 2)

    def _in_wake(self, c: int, v: float) -> float:
        """Share of its braking grip a car keeps with the downforce it has lost in the air of the car ahead [P]."""
        sim = self._race.sim
        kept = 0.5 * (sim.cond[c, COND["lift_front"]] + sim.cond[c, COND["lift_rear"]])
        lift = 0.5 * AIR_DENSITY * sim.car.lift_area * v**2 / sim.car.mass
        return float((9.81 + kept * lift) / (9.81 + lift))

    def _slowest(self, o: int, reach: float) -> float:
        """Slowest planned speed of car `o` within `reach` metres ahead of it, on its path and at its grip."""
        sim, expert = self._race.sim, self._expert
        path, levels = expert.path[o], len(expert._speeds)
        level = min(max(float(expert.level[o]), 0.0), levels - 1.0)
        here = bisect_left(expert.stations[path], sim.s[o])
        low = min(int(level), levels - 2) if levels > 1 else 0
        return slowest(expert._speeds[low][path], expert._speeds[min(low + 1, levels - 1)][path], level - low, here,
                       int(reach / expert._gap[path]) + 2, expert._n[path])
