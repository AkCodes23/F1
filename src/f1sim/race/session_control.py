"""Race control and drivers of a session without racing: some cars push, the others drive slowly and stay out of their way.

[R] 2025 Sporting Regulations 33.4 and the Race Director's notes: nobody may drive unnecessarily slowly or impede another car; a
    lap in which a car leaves the track is deleted.
[E] how slow a slow lap is, the gap a driver wants, and how far ahead a driver hears of a car that pushes.
"""
from __future__ import annotations

import numpy as np

from .control import MARGIN, CATCH_BRAKING, ControlParams, RaceControl
from .giving_way import GivingWay
from .models import ModelDrivers

GARAGE, OUT, PUSH, IN = range(4)
SHARE = np.array([np.inf, 0.72, np.inf, 0.68])    # of the ideal speed on an out lap and on an in lap [E]
WAIT_SHARE = 0.35          # of a car that makes room for itself before its lap [E]
WAITS_FROM_M = 900.0       # m before the line where it begins to [E]
GAP_S = (4.0, 7.5)         # s to the car ahead that a driver wants, drawn for each run [E]
WARNED_S = 4.0             # s behind at which a car on a slow lap hears of one that pushes [E]


class TrackLimits:
    """Which laps are spoilt. Nobody gets penalties in this simulation of a session."""

    def __init__(self, race):
        n = race.sim.n_cars
        self.race, self.strikes, self.delta = race, np.zeros(n, dtype=np.int64), np.zeros(n)
        self._off = np.zeros(n, dtype=bool)

    def update(self, gained: np.ndarray) -> None:
        sim = self.race.sim
        off = sim.off & ~sim.held
        self.strikes += off & ~self._off
        self._off = off


class SessionControl(RaceControl):
    """`mode` of each car. `until`: time of the race clock at which the flag falls; no car waits for a gap beyond it."""

    def __init__(self, race, seed: int = 0):
        n = race.sim.n_cars
        self.mode, self.until = np.full(n, GARAGE), np.inf
        self._rng = np.random.default_rng([seed, 11])
        self.gap_s = np.full(n, np.mean(GAP_S))
        super().__init__(race, ControlParams(neutralise=False))
        self._stewards = TrackLimits(race)

    def set_mode(self, c: int, mode: int) -> None:
        self.mode[c] = mode
        if mode == OUT:
            self.gap_s[c] = self._rng.uniform(*GAP_S)

    def _look(self) -> None:
        super()._look()
        self.blue[:] = False     # nobody is lapped

    def _instruct(self) -> None:
        sim, p = self.race.sim, self.params
        following = (self.sector + 1) % p.sectors
        to_next = (self._sector_m * (self.sector + 1) - sim.s) % self._lap
        self.neutral_share = np.where(self._waits(), WAIT_SHARE, SHARE[self.mode])
        self.race.pits.neutral_share[:] = 1.0
        share = np.minimum(self.neutral_share, self.yellow_share[self.flags[self.sector]])
        self.speed_limit = share * self.ideal[sim.near]
        self.no_passing = self.flags[self.sector] > 0
        ahead = np.minimum(self.neutral_share, self.yellow_share[self.flags[following]]) * self.ideal[self._starts[following]]
        self._limit_accel(share, np.sqrt((MARGIN * ahead)**2 + 2 * CATCH_BRAKING * to_next))

    def _waits(self) -> np.ndarray:
        """Cars at the end of their out lap that let the one ahead get away, while there is time for it."""
        sim, on_road = self.race.sim, self.present & self.race.running
        to_line = self._lap - sim.s
        waits = np.zeros(sim.n_cars, dtype=bool)
        for c in np.flatnonzero((self.mode == OUT) & on_road & (to_line < WAITS_FROM_M)):
            rest = to_line[c] / max(WAIT_SHARE * float(self.ideal[sim.near[c]]), 10.0)
            if self.race.t + rest > self.until - 2.0:
                continue
            way = np.where(on_road & (self.mode != IN), self.ahead[c], -1.0)
            near = way[way > 0]
            pushing = float(self.ideal[sim.near[c]])
            waits[c] = len(near) > 0 and near.min() < self.gap_s[c] * pushing
        return waits


class LetThemBy:
    """In place of team orders (team_orders.py): a car on a slow lap is asked to let the car by that pushes behind it."""

    def __init__(self, drivers):
        n = drivers.race.sim.n_cars
        self._drivers, self.asked, self.mate = drivers, np.zeros(n, dtype=bool), np.full(n, -1)

    def update(self) -> None:
        control, sim = self._drivers.control, self._drivers.race.sim
        pushes, slow = (control.mode == PUSH) & control.present, (control.mode != PUSH) & control.present
        back = np.where(pushes, -control.ahead, np.inf)
        back = np.where(back > 0, back, np.inf)
        self.mate = back.argmin(axis=1)
        self.asked = slow & (back.min(axis=1) < WARNED_S * np.maximum(sim.v[self.mate], 20.0))

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, wanted: int) -> int:
        return wanted

    def threatens(self, c: int, ahead: np.ndarray) -> bool:
        return True              # nobody defends a place


class SessionDrivers(ModelDrivers):
    """The drivers of a race, who now drive for time."""

    def __init__(self, race, control: SessionControl, policies, **options):
        super().__init__(race, control, policies, **options)
        self.orders = LetThemBy(self)
        self.way = GivingWay(self)
