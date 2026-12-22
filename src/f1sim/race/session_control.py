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
from .paths import LEFT, LINE, RIGHT
from .warming import Warming

GARAGE, OUT, PUSH, IN = range(4)
SHARE = np.array([np.inf, 0.72, np.inf, 0.68])    # of the ideal speed on an out lap and on an in lap [E]
WAIT_SHARE = 0.35          # of a car that makes room for itself before its lap [E]
WAITS_FOR_M = 600.0        # m before the last corner where it begins to; from that corner on it is at full speed [E]
LAUNCH_M = 1200.0          # m before the line where the last corner is looked for; without one, the run-up starts there [E]
GAP_S = (4.0, 7.5)         # s to the car ahead that a driver wants, drawn for each run [E]
WARNED_S = 7.0             # s behind at which a car on a slow lap hears of one that pushes [E]
SETTLED_S = 1.5            # s before it is there at which the slow car stays where it is [E]
BESIDE_M, CLEAR_M = 30.0, 2.6      # m of road on which one passes the other [P], and how far from its line the slow one has to be [E]
IN_WAY_M = 2.3             # as in drivers.py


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
        self.asked = np.zeros(n, dtype=bool)     # to let a car by that pushes
        self.gap_s, self.effort = np.full(n, np.mean(GAP_S)), np.ones(n)     # `effort`: warming.py
        super().__init__(race, ControlParams(neutralise=False))
        self._stewards = TrackLimits(race)
        rest = int(LAUNCH_M / self._lap * len(self.ideal))
        self.launch_m = (rest - int(self.ideal[-rest:].argmin())) / len(self.ideal) * self._lap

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
        free = (self.mode == OUT) & (self._lap - sim.s < self.launch_m) & (self.race.t < self.until)
        self.neutral_share = np.where(free, np.inf, np.where(self._waits(), WAIT_SHARE, SHARE[self.mode] * self.effort))
        self.race.pits.neutral_share[:] = 1.0
        share = np.minimum(self.neutral_share, self.yellow_share[self.flags[self.sector]])
        self.speed_limit = share * self.ideal[sim.near]
        self.no_passing = self.flags[self.sector] > 0
        ahead = np.minimum(self.neutral_share, self.yellow_share[self.flags[following]]) * self.ideal[self._starts[following]]
        self._limit_accel(share, np.sqrt((MARGIN * ahead)**2 + 2 * CATCH_BRAKING * to_next))

    def _waits(self) -> np.ndarray:
        """Cars near the end of their out lap that let the one ahead get away, while there is time for it."""
        sim, on_road = self.race.sim, self.present & self.race.running
        to_line = self._lap - sim.s
        zone = (to_line > self.launch_m) & (to_line < self.launch_m + WAITS_FOR_M)
        waits = np.zeros(sim.n_cars, dtype=bool)
        for c in np.flatnonzero((self.mode == OUT) & on_road & ~self.asked & zone):
            rest = to_line[c] / max(WAIT_SHARE * float(self.ideal[sim.near[c]]), 10.0) + self.launch_m / 60.0
            if self.race.t + rest > self.until - 2.0:
                continue
            way = np.where(on_road & (self.mode != IN), self.ahead[c], -1.0)
            near = way[way > 0]
            pushing = float(self.ideal[sim.near[c]])
            waits[c] = len(near) > 0 and near.min() < self.gap_s[c] * pushing
        return waits


class ClearingOff(GivingWay):
    """A car on a slow lap picks the half of the road that is clear where the other will catch it, and slows down if neither is.

    Waiting for a straight, as a lapped car in a race does, would cost the one behind seconds of its lap."""

    def __init__(self, drivers):
        super().__init__(drivers)
        control, paths, step = drivers.control, drivers.paths, 5.0
        self._step, self._at = step, np.arange(0.0, paths.length, step)
        ideal = np.maximum(control.ideal[(self._at / paths.length * len(control.ideal)).astype(int)], 5.0)
        self._clock = np.append(0.0, np.cumsum(step / ideal))        # s of the ideal lap at each place
        line = paths.lateral(LINE, self._at)
        across = [np.abs(paths.lateral(side, self._at) - line) for side in (LEFT, RIGHT)]
        near = int(BESIDE_M / step)
        self._room = {side: np.min([np.roll(x, k) for k in range(-near, near + 1)], axis=0) for side, x in zip((LEFT, RIGHT), across)}
        self.slower = np.ones(len(self.wanted))

    def update(self, asked: np.ndarray, mate: np.ndarray) -> None:
        self.whom = np.where(asked, mate, -1)
        self.wanted = asked.copy()
        for c in np.flatnonzero(asked):
            self._decide(c)
        self.side[~asked], self.slower[~asked] = LINE, 1.0

    def _time(self, s) -> float:
        return float(np.interp(s % self._drivers.paths.length, np.append(self._at, self._drivers.paths.length), self._clock))

    def _decide(self, c: int) -> None:
        s = self._drivers.race.sim.s
        lap, share = self._clock[-1], SHARE[self._drivers.control.mode[c]]
        here = self._time(s[c])
        left = (here - self._time(s[self.whom[c]])) % lap
        if left < SETTLED_S and self.side[c] != LINE:         # it is here: no more changes
            return
        tried = []
        for slower in (self.slower[c], 1.0, 0.85, 0.7, 0.55):
            own = share * slower
            place = np.interp((here + left * own / (1 - own)) % lap, self._clock, np.append(self._at, self._drivers.paths.length))
            k = int(place / self._step) % len(self._at)
            side = max((LEFT, RIGHT), key=lambda p: self._room[p][k] + 0.5 * (p == self.side[c]))
            tried.append((self._room[side][k], slower, side))
            if self._room[side][k] > CLEAR_M:
                break
        self.slower[c], self.side[c] = max(tried)[1:] if tried[-1][0] <= CLEAR_M else tried[-1][1:]

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, usual: int) -> int:
        return int(self.side[c]) if self.wanted[c] and self.side[c] != LINE else usual

    def ease(self, c: int) -> float:
        return np.inf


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
        self.asked = control.asked = slow & (back.min(axis=1) < WARNED_S * np.maximum(sim.v[self.mate], 20.0))

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, wanted: int) -> int:
        return wanted

    def threatens(self, c: int, ahead: np.ndarray) -> bool:
        return True              # nobody defends a place


class SessionDrivers(ModelDrivers):
    """The drivers of a race, who now drive for time."""

    def __init__(self, race, control: SessionControl, policies, **options):
        super().__init__(race, control, policies, **options)
        self.orders = LetThemBy(self)
        self.way, self.warming = ClearingOff(self), Warming(self)

    def act(self) -> np.ndarray:
        control = self.control
        self.warming.update((control.mode == OUT) & control.present & self.race.running)
        control.effort = self.warming.effort * self.way.slower
        return super().act()

    def _in_the_way(self, c: int, others: np.ndarray) -> np.ndarray:
        """Without the slow cars that have left the line for one that pushes: it drives as if they were not there."""
        if self.control.mode[c] != PUSH or not len(others):
            return others
        sim = self.race.sim
        side, apart = self.way.side[others], lambda path, s: np.abs(path - self.paths.lateral(LINE, s))
        gap = (sim.s[others] - sim.s[c]) % self.paths.length
        until = np.minimum(gap / np.maximum(sim.v[c] - sim.v[others], 1.0), 5.0)
        there = sim.s[others] + sim.v[others] * until * np.array([0.5, 0.75, 1.0, 1.25])[:, None]     # where they meet
        clear = (apart(self.paths.lateral(side, there), there) > IN_WAY_M).all(axis=0)
        aside = apart(sim.lateral[others], sim.s[others]) > IN_WAY_M
        return others[~(aside & clear & (side != LINE))]

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        return super()._wanted(c, self._in_the_way(c, others), ahead)

    def _follow(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        return super()._follow(c, self._in_the_way(c, others), ahead)

    def _keep_on_road(self, v: np.ndarray) -> None:
        self.expert.aside = self.expert.aside + self.warming.aside
        super()._keep_on_road(v)
