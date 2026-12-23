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
WAITS_FOR_M = 1500.0        # m before the last corner where it begins to; from that corner on it is at full speed [E]
LAUNCH_M = 1200.0          # m before the line where the last corner is looked for; without one, the run-up starts there [E]
GAP_S = (4.0, 7.5)         # s to the car ahead that a driver wants, drawn for each run [E]
WARNED_S = 8.0             # s behind at which a car on a slow lap hears of one that pushes [E]
NEAR_S = 3.0               # ...or when its own lap is about to begin: behind that it can go first [E]
STEP_M, BEFORE_M, AFTER_M = 5.0, 60.0, 50.0     # m of road around the place where one passes the other [P]
CLEAR_M, QUICK_MPS = 2.6, 45.0     # how far from its line the slow one has to be there, and how fast the road [E]
SLOW_RANGE = (0.35, 0.74)  # share of the ideal speed at which a driver is ready to drive for it [E]
LAG_S = 8.0                # over which a driver judges how much slower than asked it goes in the bends [E]
KEEPS = 0.08               # so much better has another place to be to change the plan [E]
ASIDE_S, AFTER_S = 3.2, 0.8        # s before the other is there to move over, and after it to stay there [E]...
HERE_S = 4.5               # ...if the place is no further away than this
PUSHES, BESIDE_M = 1.07, 9.0       # times the plan that a lap against the clock takes [M]; m between two cars side by side
TRUSTS_S = 2.0             # s behind a slow car until which one that pushes relies on it to be gone in time [E]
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
        free = (self.mode == OUT) & (self._lap - sim.s < self.launch_m) & (self.race.t < self.until) & ~self.asked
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
    """A car on a slow lap picks the place where the one that pushes will go by, on a fast part of the road with room beside the racing
    line, and drives so fast that both are there together. A bend, where the line needs all of the road, is no place for it."""

    def __init__(self, drivers):
        super().__init__(drivers)
        control, paths, n = drivers.control, drivers.paths, len(self.wanted)
        steps = int(np.ceil(paths.length / STEP_M))
        self._at = np.linspace(0.0, paths.length, steps + 1)
        ideal = np.maximum(control.ideal[(self._at[:-1] / paths.length * len(control.ideal)).astype(int)], 5.0)
        plan = drivers.expert.plans[LINE]
        order = np.argsort(plan.line.station_s)
        pushes = np.interp(self._at[:-1], plan.line.station_s[order], plan.speed[order], period=paths.length)
        self._slow, self._fast = (np.append(0.0, np.cumsum(paths.length / steps / v)) for v in (ideal, pushes))    # s at each place
        around = np.arange(-int(BEFORE_M / STEP_M), int(AFTER_M / STEP_M) + 1)
        least = lambda x: x[(np.arange(steps)[:, None] + around) % steps].min(axis=1)
        line = paths.lateral(LINE, self._at[:-1])
        room = np.array([least(np.abs(paths.lateral(side, self._at[:-1]) - line)) for side in (LEFT, RIGHT)])
        quick = least(ideal)
        self._sides = np.where(room[0] > room[1], LEFT, RIGHT)
        self._good = (room.max(axis=0) > CLEAR_M) & (quick > min(QUICK_MPS, np.quantile(quick, 0.7)))
        self._kept = np.full(n, 0.95)     # speed as a share of what was asked
        self.slower, self._target, self._until = np.ones(n), np.full(n, -1), np.full(n, -np.inf)

    def update(self, asked: np.ndarray, mate: np.ndarray) -> None:
        control, sim = self._drivers.control, self._drivers.race.sim
        kept = np.clip(sim.v / np.maximum(np.minimum(control.speed_limit, control.ideal[sim.near]), 5.0), 0.7, 1.0)
        self._kept += (kept - self._kept) * sim.dt / LAG_S
        self.whom, self.wanted = np.where(asked, mate, -1), asked.copy()
        for c in np.flatnonzero(asked):
            self._meet(c)
        self.side[~asked & (self._drivers.race.t > self._until)] = LINE
        self.slower[~asked], self._target[~asked] = 1.0, -1

    def _time(self, car: int, clock: np.ndarray) -> float:
        paths = self._drivers.paths
        return float(np.interp(self._drivers.race.sim.s[car] % paths.length, self._at, clock))

    def behind_s(self, c: int, other: int) -> float:
        """Seconds that `other` needs at full speed to where `c` is now."""
        return (self._time(c, self._fast) - self._time(other, self._fast)) % self._fast[-1]

    def _meet(self, c: int) -> None:
        now, time = self._drivers.race.t, self._time
        left = self.behind_s(c, self.whom[c])
        to = (self._slow[:-1] - time(c, self._slow)) % self._slow[-1]     # s to every place at the speed that shares count from...
        other = left + (self._fast[:-1] - time(c, self._fast)) % self._fast[-1]
        share = to / (PUSHES * other)                                     # ...and the share of it that takes this car there in time
        usual = SHARE[self._drivers.control.mode[c]]
        cost = np.abs(share - usual) + 1e3 * (~self._good | (share > SLOW_RANGE[1]))
        if self._target[c] >= 0:
            cost[self._target[c]] -= KEEPS
        k = self._target[c] = int(cost.argmin())
        self.slower[c] = np.clip(share[k] / self._kept[c], *SLOW_RANGE) / usual
        if left < ASIDE_S and (self.side[c] != LINE or to[k] < HERE_S):     # caught too early it stays on the line, in nobody's blind spot
            if self.side[c] == LINE:
                self.side[c] = self._sides[k]
            self._until[c] = now + AFTER_S

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, usual: int) -> int:
        return int(self.side[c]) if self.side[c] != LINE and self._drivers.control.mode[c] != PUSH else usual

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
        going = (control.mode == OUT) & (sim.tracks[0].length - sim.s < control.launch_m)      # its own lap begins
        self.asked = control.asked = slow & (back.min(axis=1) < np.where(going, NEAR_S, WARNED_S) * np.maximum(sim.v[self.mate], 20.0))

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, wanted: int) -> int:
        return wanted

    def threatens(self, c: int, ahead: np.ndarray) -> bool:
        return True              # nobody defends a place


class SessionDrivers(ModelDrivers):
    """The drivers of a race, who now drive for time."""

    def __init__(self, race, control: SessionControl, policies, **options):
        super().__init__(race, control, policies, **options)
        self.lessons = None      # learnt in practice; each slide of a lap at the limit would only make the next one slower (lessons.py)
        self.orders = LetThemBy(self)
        self.way, self.warm_up = ClearingOff(self), Warming(self)

    def act(self) -> np.ndarray:
        control = self.control
        self.warm_up.update((control.mode == OUT) & control.present & self.race.running & ~control.asked)
        control.effort = self.warm_up.effort * self.way.slower
        return super().act()

    def _in_the_way(self, c: int, others: np.ndarray) -> np.ndarray:
        """Without the slow cars that have left the line for one that pushes, or still have time to do so: it drives as if they were not there.
        Else it would brake in front of every hairpin with a slow car in it, which is gone by the time that it gets there itself."""
        if self.control.mode[c] != PUSH or not len(others):
            return others
        sim = self.race.sim
        slow, behind_s = self.control.mode[others] != PUSH, np.array([self.way.behind_s(o, c) for o in others])
        others = others[~(slow & (behind_s > TRUSTS_S))]
        side, v = self.way.side[others], sim.v
        apart = lambda path, s: np.abs(path - self.paths.lateral(LINE, s))
        gap, t = (sim.s[others] - sim.s[c]) % self.paths.length, np.arange(0.0, 4.0, 0.2)[:, None]
        there = sim.s[others] + v[others] * t
        beside = np.abs(gap + (v[others] - v[c]) * t) < BESIDE_M
        clear = (~beside | (apart(self.paths.lateral(side, there), there) > IN_WAY_M)).all(axis=0)
        aside = apart(sim.lateral[others], sim.s[others]) > IN_WAY_M
        return others[~(aside & clear & (side != LINE) & (self.control.mode[others] != PUSH))]

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        return super()._wanted(c, self._in_the_way(c, others), ahead)

    def _follow(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        return super()._follow(c, self._in_the_way(c, others), ahead)

    def _keep_on_road(self, v: np.ndarray) -> None:
        self.expert.aside = self.expert.aside + self.warm_up.aside
        super()._keep_on_road(v)
