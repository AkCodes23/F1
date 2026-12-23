"""What race control does around a start: the formation lap, and the laps behind a safety car that end in a rolling restart.

Formation lap (Realism.formation_lap). The cars leave the grid in order, drive a slow lap close together, warm their tyres and brakes
(warming.py) and stop on their places again. Then the lights go on, and the race clock is 0 when they go out. So the temperatures at the start
are those that the lap and the wait on the grid leave, instead of the 70 C of the blankets.
Rolling restart (Realism.rolling_restart). When the safety car has left the road, the leader sets the pace until it wants to go; the
others follow. Nobody passes before the line, and DRS stays shut for one lap more.

[R] Formation lap: pole first; no practice starts, as tight as possible, passing only a car that is delayed: B5.6 of Section B of the F1
    Regulations for 2026, issue 04 (fia.com). The same articles of 2025 (44) could not be read in full.
[R] DRS "after he has completed one (1) lap after the start or following a safety car period": 2025 Sporting Regulations, issue 1, 22.1 c
[R] the safety car goes in, the leader dictates the pace, no passing before the line: control.py, B5.13
[M] public timing of 18 races of 2025, medians: a lap in the queue takes 1.5 times a race lap, a lap before the queue has formed 1.35 times; cars
    cross the line 1.2 to 1.7 s apart in the queue, and 0.15 to 0.5 s apart at a restart (16 to 19 cars within 4 to 9 s)
[E] all other speeds, where a leader goes, and the 20 s that the last row needs before the lights
Left out: a delayed car getting its place back, cars that start from the pit lane, extra formation laps, a start behind the safety car.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from f1sim.sim.power_unit import PowerUnit

from .control import CLOSE_M, CLOSE_S, KEEP_SPEED, QUEUE_M, RESTART, SAFETY_CAR, SC_ENDING, VSC, ControlParams
from .red_flag import FORMATION, TAKE_M, StoppableControl
from .trail import Trail

FORMATION_SHARE = 0.70              # of the ideal speed [E]
BEFORE_S = 300.0                    # on the race clock: longer than any formation lap takes
WARMS = (0.04, 0.88)                # part of the lap on which drivers warm their tyres [E]
LONGEST_LAP_S = 240.0               # a car that is not back by then is brought to its place [E]
LEADER_SHARE = 0.55                 # of the ideal speed: the pace of the leader before it goes [E]
NEUTRAL = dict(vsc_share=0.80, catch_share=0.95, sc_share=0.70)   # of the ideal speed, for the lap times below [M]
QUEUE_S, RESTART_S = 1.4, 0.6        # wanted behind the car in front, in the queue and while the leader waits to go [F] to the gaps below
BUNCH_UP = 0.5                      # of the lap before the safety car leaves the road: the leader slows the others down [E]
CLOSING = 18.0                      # m/s^2 planned to slow down behind a car; a car in the next bend soon drives on [E]
LOST = 3.0                          # times the gap at which a car counts as in the queue: it is out of it again [E]
GOES = (0.1, 0.95)                  # part of the way from the entry of the pit lane to the line at which it goes [E]


class GrandPrixControl(StoppableControl):
    """`warms`: cars whose drivers warm their tyres now. `effort`: times the speed of the slow lap, set by the drivers."""

    def __init__(self, race, params: ControlParams = ControlParams()):
        n = race.sim.n_cars
        self.effort, self.warms = np.ones(n), np.zeros(n, dtype=bool)
        self._goes_at, self._drs_from = -np.inf, np.full(n, -np.inf)
        self._draw = np.random.default_rng([race.seed, 14])
        if race.realism.rolling_restart and params == ControlParams(neutralise=params.neutralise):
            params = replace(params, **NEUTRAL)
        super().__init__(race, params)
        if race.realism.rolling_restart:
            self._closing = CLOSING
        self._trail = Trail(self._lap, len(self.ideal))
        self._usual = params
        if race.realism.formation_lap and race.t == 0 and not race.sim.v.any() and not race.sim.travelled.any():
            self._send_off()

    # --- formation lap -------------------------------------------------------------------------------------------

    def _send_off(self) -> None:
        race, sim = self.race, self.race.sim
        self._slot = np.abs(race.distance[:, None] - race.grid.distance).argmin(axis=1)
        sim.start -= self._lap                          # the lap before the first one
        self._before = race.distance.copy()
        race.t = -BEFORE_S
        sim.t[:] = race.t
        self.params, self.state = replace(self._usual, vsc_share=FORMATION_SHARE, sc_share=0.5), FORMATION
        self._fuel = None if sim.condition is None else sim.condition.state.fuel.copy()
        self._mode("harvest")
        self._say("FORMATION LAP")

    def _mode(self, ers: str) -> None:
        unit = next((e for e in self.race.sim.effects if isinstance(e, PowerUnit)), None)
        if unit is not None:
            unit.set_mode(slice(None), ers=ers)

    def _direct(self, now: np.ndarray, called: int) -> None:
        if self.state != FORMATION:
            before = self.state
            super()._direct(now, called)
            if self.race.realism.rolling_restart:
                self._watch_restart(before, now)
            return
        race, sim = self.race, self.race.sim
        self.timed[:] = False
        race._standing[:] = 0.0
        self._slot[race.out] = -1
        driven = (now + self._lap - race.grid.distance[np.maximum(self._slot, 0)]) / self._lap       # of the lap
        self.warms = (driven > WARMS[0]) & (driven < WARMS[1]) & self.present & race.running
        late = race.t > LONGEST_LAP_S - BEFORE_S
        waiting = (self._slot >= 0) & ~self._parked
        for c in np.flatnonzero(waiting & (late | (driven > 0.5) & (self._to_slot() < TAKE_M))):
            self._parked[c] = sim.held[c] = True
            if late:
                sim.travelled[c] += (1 - driven[c]) * self._lap
                self._put(c, 0.0, 0.0)
        for c in np.flatnonzero(self._parked & ~race.out):
            self._roll(c)
        if self._parked[self._slot >= 0].all() and not sim.v[self._parked].any():
            self._line_up()

    def _line_up(self) -> None:
        """All stand on their places: lights. The clock is set so that they go out at 0."""
        race, sim = self.race, self.race.sim
        cars = np.flatnonzero(self._parked & ~race.out)
        sim.travelled[cars] += race.grid.distance[self._slot[cars]] - race.distance[cars]
        sim.laps[:], sim.last_lap[:], sim._crossed[:], race.best_lap[:] = 0, np.nan, 0.0, np.nan
        sim.held[cars] = False
        if self._fuel is not None:                      # the fuel of this lap comes on top of that for the race [E]
            sim.condition.state.fuel[:] = self._fuel
        self._mode("race")
        race._moved[:] = self._moved[:] = False
        race.passes[:] = 0
        self.warms[:], self._parked[:] = False, False
        self.params = self._usual
        race.order, self._before = race._order(), race.distance.copy()
        starts = getattr(race, "starts", None)
        if starts is not None:
            starts.begin()
            shift, starts.out_at = starts.out_at, 0.0
        else:
            shift = race.t
        race.t -= shift
        sim.t[:] = race.t
        self._go_green()

    # --- rolling restart -----------------------------------------------------------------------------------------

    def _watch_restart(self, before: int, now: np.ndarray) -> None:
        race = self.race
        if self.state == RESTART and before != RESTART:
            first = now[race.running].max(initial=0.0)
            line = (np.floor(first / self._lap) + 1) * self._lap
            self._goes_at = first + self._draw.uniform(*GOES) * (line - first)
            self._drs_from[:] = np.inf
        crossed = np.isinf(self._drs_from) & (self._drs_from > 0) & self._freed
        self._drs_from[crossed] = now[crossed] + self._lap

    def _behind_car(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In a queue cars keep a time behind the car in front (trail.py), and more than a safe distance."""
        speed, accel, gap = super()._behind_car()
        held = self._held_up()
        if self.state not in (SAFETY_CAR, SC_ENDING, RESTART) or not self.race.realism.rolling_restart:
            return speed, accel, gap
        sim, now = self.race.sim, self.race.t
        counts = self.present & ~self.passable & ~self.exempt
        if held or self.state != RESTART:
            wanted, pace = (RESTART_S, LEADER_SHARE) if held else (QUEUE_S, self.params.sc_share)
            soon = self.ideal[self._trail.cell(sim.s + np.maximum(sim.v, 0.0) / KEEP_SPEED)]    # makes up for the slow reaction
            by_time = np.where(counts & self._queued(), soon * pace * self._trail.share(sim.s, now, wanted), np.inf)
            accel, speed = np.where(by_time < speed, 0.0, accel), np.minimum(speed, by_time)
        self._trail.leave(sim.s[counts], sim.v[counts], now, sim.dt)
        if np.isfinite(self._sc_d):
            self._trail.leave(np.array([self._sc_d % self._lap]), np.array([self._sc_v]), now, sim.dt)
        return speed, accel, gap

    def _queued(self) -> np.ndarray:
        """Cars that follow one: not the leader while the safety car is still waiting for it, or has gone in."""
        if self._caught and self.state != RESTART and not self._held_up():
            return np.ones(len(self.present), dtype=bool)
        return np.arange(len(self.present)) != np.where(self.race.running, self.race.distance, -np.inf).argmax()

    def _queue_gap(self, v: np.ndarray, front_v: np.ndarray) -> np.ndarray:
        """The least distance: by the speed of the car in front, so that a car may come close to one that is in a bend."""
        if not self.race.realism.rolling_restart:
            return super()._queue_gap(v, front_v)
        return CLOSE_M + CLOSE_S * np.maximum(front_v, 0.0)

    def _queue(self) -> None:
        """A car that falls well back, as after a stop, has to join again."""
        if self.race.realism.rolling_restart:
            order = np.argsort(self._to_sc, kind="stable")
            order = order[self.present[order] & ~self.passable[order]]
            self._joined[order[np.diff(self._to_sc[order], prepend=0.0) > LOST * QUEUE_M]] = False
            self._joined[~self.present] = False
        super()._queue()

    def _held_up(self) -> bool:
        """The leader sets the pace and has not gone yet: from the last part of the lap in which the safety car goes in."""
        if not self.race.realism.rolling_restart or self.state not in (SC_ENDING, RESTART):
            return False
        if self.state == SC_ENDING:
            return self._caught and self._in_at - self._sc_d < BUNCH_UP * self._lap
        return self.race.distance[self.race.running].max(initial=0) < self._goes_at

    def update(self) -> None:
        super().update()
        shut = self.race.distance < self._drs_from
        if shut.any():
            self.race.eligible[shut] = self.race._lines.eligible[shut] = False

    # --- both ----------------------------------------------------------------------------------------------------

    def _instruct(self) -> None:
        if self.state != FORMATION:
            return super()._instruct()
        self.state = VSC                                # the same rules as for a slow field: a speed and no passing
        super()._instruct()
        self.state = FORMATION
        self._slow_for_places(self.race.distance > -self._lap / 2)

    def _limit_accel(self, share: np.ndarray, before_next: np.ndarray) -> None:
        if self.state == VSC and self.params is not self._usual:
            share = share * self.effort
            self.speed_limit = self.speed_limit * self.effort
        elif self._held_up():
            race = self.race
            leads = np.arange(len(share)) == np.where(race.running, race.distance, -np.inf).argmax()
            own = np.where(leads, LEADER_SHARE, self.params.catch_share)
            share = np.minimum(share, own)
            self.speed_limit = np.minimum(self.speed_limit, own * self.ideal[race.sim.near])
        super()._limit_accel(share, before_next)
