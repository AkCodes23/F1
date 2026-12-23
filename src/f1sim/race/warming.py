"""How drivers bring tyres and brakes to temperature on a slow lap: they weave on the straights, and speed up and brake in turns.

Tyres leave the garage at the 70 C of the blankets [R] (2025 Technical and Sporting notes in car/condition_params.py) and work best near
100 C [E]. Slow driving cools them, so a lap against the clock or a start after an ordinary slow lap would be one on cold tyres.
The heat itself is not put in: it comes from the sliding and braking that these movements cause, by the usual equations of the tyre.

[E] how wide and how fast a driver weaves, and how hard the bursts are; docs/TEAMS.md has the temperatures that come out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AHEAD_S = 2.0          # the road must be straight for this long
RAMP_S = 1.0           # to begin and to end weaving


@dataclass(frozen=True)
class WarmingParams:
    weave_m: float = 1.5       # to each side
    weave_s: float = 3.2       # from side to side and back
    burst: float = 0.20        # share of the speed by which it rises and falls
    burst_s: float = 5.0

    def __post_init__(self):
        if not 0 <= self.weave_m <= 4 or not 0 <= self.burst < 0.6 or min(self.weave_s, self.burst_s) < 1:
            raise ValueError("a car weaves up to 4 m to each side, and nothing repeats faster than once a second")


class Warming:
    """`aside`: (3, cars) m, m/s and m/s^2 beside the path, for ExpertDriver.aside. `effort`: times the speed of the slow lap."""

    def __init__(self, drivers, params: WarmingParams = WarmingParams()):
        n = drivers.race.sim.n_cars
        self._drivers, self.params = drivers, params
        self._size, self._side = np.zeros(n), np.where(np.arange(n) % 2, 1.0, -1.0)     # neighbours begin to opposite sides
        self._since = np.zeros(n)
        self.aside, self.effort = np.zeros((3, n)), np.ones(n)

    def update(self, who: np.ndarray) -> None:
        """Once per step. `who`: cars whose drivers warm their tyres now."""
        p, sim = self.params, self._drivers.race.sim
        straight = np.array([w and self._drivers._straight(c, AHEAD_S) for c, w in enumerate(who)])
        way = np.where(straight, 1.0, -1.0)
        size = np.clip(self._size + way * sim.dt / RAMP_S, 0.0, 1.0)
        growing, self._size = (size - self._size) / sim.dt, size
        self._since = np.where(size > 0, self._since + sim.dt, 0.0)      # the swing ends evenly, never with a jump
        turn = 2 * np.pi / p.weave_s
        angle = turn * self._since
        side = p.weave_m * self._side
        self.aside = side * np.array([size * np.sin(angle), size * turn * np.cos(angle) + growing * np.sin(angle),
                                      -size * turn**2 * np.sin(angle) + 2 * growing * turn * np.cos(angle)])
        wave = np.where(self._since % p.burst_s < p.burst_s / 2, 1.0, -1.0)
        self.effort = np.where(straight, 1 + p.burst * wave, 1.0)
