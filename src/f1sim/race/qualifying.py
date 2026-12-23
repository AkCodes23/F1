"""Qualifying as a contest: all cars share the road, with out laps, laps against the clock and in laps, and a set of tyres for each run.

    contest = QualifyingContest(race, session, pace=pace, sets=sets); contest.run()     # `session`: weekend.Qualifying

Everything that decides a grid is driven, not drawn: rubber goes down with every car that passes (sim/weather.py), a car ahead gives a tow
or spoils the air, a slow one is in the way, tyres have to be warmed up, and no driver laps twice the same (form.py).

[M] over the 23 dry sessions of 2025 (formula1.com, docs/TEAMS.md) drivers who went on improved by 0.37% of a lap from the first segment
    to the second and by 0.18% from there to the third.
[F] COMMIT: rubber alone gives less than a fifth of those steps here, so drivers keep something back until it counts.
    The last value is not 0: with all the grip of the plan the car slides, and more laps go wrong.
[E] GREEN: how rubbered-in the road is at the start, after practice and the support races.
[R] the segments and who is eliminated: points.py. A lap begun before the flag counts: weekend.py.
[E] when cars go out, how long they need between two runs, and when a driver who is safe saves a set.
Left out: a second lap on the same set, and cars that wait for the tow of a team mate.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

from f1sim.car.condition_params import INTERMEDIATE, SOFT, WET
from f1sim.sim.weather import Sky

from .garages import Garages
from .session_control import IN, OUT, PUSH, SHARE, SessionControl, SessionDrivers
from .tyre_sets import FOR_QUALIFYING, TyreSet, TyreSets
from .weekend import Qualifying

GREEN = 0.75
RUN_LAPS, SPARE_KG, KG_PER_KM = 3, 1.5, 0.31       # fuel of a run: out, one timed lap and in [E]
LANE_S, TURN_S = 25.0, 150.0                       # from the garage to the road, and between two runs [E]
FIRST_RUN = (10.0, 60.0)                           # s after the start of the segment for the first car [E]
LAST_LINE = (20.0, 45.0)                           # s before the flag at which the last car means to begin its last lap [E]
ROOM_S = (8.0, 13.0)                              # s between two cars that leave one after the other [E]
SAFE = 0.012                                       # share of the time by which a driver is safe and stays in [E]
STOP_S = 420.0                                     # a red flag lasts this long after the last car is in [E]
COMMIT = (-0.036, -0.024, -0.018)                 # share of the grip that a driver keeps back in each segment [F]
INTER_MM, WET_MM = 0.15, 1.2                       # water from which these tyres are used [E]


class Run(NamedTuple):
    segment: str
    car: int
    tyres: TyreSet
    begun: float           # on the clock of the session
    seconds: float
    valid: bool
    gap_s: float           # to the car ahead at the start of the lap


class QualifyingContest:
    """`runs`: every timed lap, in order."""

    def __init__(self, race, session: Qualifying, pace: np.ndarray, sets: TyreSets | None = None,
                 compounds: Sequence[int] = (SOFT, SOFT, SOFT), policies=None, seed: int = 0, green: float = GREEN):
        n = race.sim.n_cars
        self.race, self.session, self.compounds = race, session, tuple(compounds)
        self.sets = sets or TyreSets(n, FOR_QUALIFYING[False])
        race.pits = self.garages = Garages(race)
        self.control = SessionControl(race, seed)
        self.drivers = SessionDrivers(race, self.control, policies or [None] * n, pace=pace, fast=True)
        self.runs: list[Run] = []
        self._rng = np.random.default_rng([seed, 12])
        self._clock, self._end = session.time, 0.0
        self._pace = self.drivers.pace.copy()
        self._on: list[TyreSet | None] = [None] * n
        self._began, self._gap, self._strikes = np.zeros(n), np.full(n, np.inf), np.zeros(n, dtype=np.int64)
        self._plans: dict[int, list[float]] = {}
        self._gone, self._red = race.out.copy(), False
        self._lap_s = race.pits.model.base
        self._sky = next((e for e in race.sim.effects if isinstance(e, Sky)), None)
        if self._sky is not None and not self._sky.water.any():
            self._sky.resurface(rubber=green)

    def run(self) -> None:
        """All three segments. The session is finished afterwards."""
        fmt = self.session.format
        for i, minutes in enumerate(fmt.minutes):
            self._segment(i, 60.0 * minutes)
            if i < len(fmt.breaks):
                self._clock = self._end + 60.0 * fmt.breaks[i]
                self.session.advance(self._clock)
        self.session.finish()

    # ---------------------------------------------------------------- when to go out

    def _segment(self, i: int, seconds: float) -> None:
        self._end = self._clock + seconds
        self._plans = self._plan_all(seconds)
        while True:
            self._send(i)
            if self.garages.parked[~self.race.out].all():
                if self._red:
                    self._resume()
                due = [times[0] for times in self._plans.values() if times]
                if not due:
                    return
                self._clock = max(self._clock, min(due))
                if self._clock >= self._end:
                    return
                continue_after = self._send(i)
                if not continue_after:
                    continue
            self._step(i)

    def _plan_all(self, seconds: float) -> dict[int, list[float]]:
        """Clock times at which each car leaves its garage: early, and so that its last lap begins before the flag.

        Teams send their cars into gaps, so nobody has to stand in a queue at the line on tyres that get cold. The last to go are drawn
        by lot: the road is best then, and so is the risk of not making it.
        """
        cars = [int(c) for c in self._rng.permutation([c for c in self.session.running if not self.race.out[c]])]
        out, room = LANE_S + self._lap_s / SHARE[OUT], self._rng.uniform(*ROOM_S, len(cars))
        room[0] = self._rng.uniform(*LAST_LINE)
        last = np.maximum(seconds - np.cumsum(room) - out, 0.0)
        first = self._rng.uniform(*FIRST_RUN) + np.cumsum(self._rng.uniform(*ROOM_S, len(cars))[::-1])[::-1]
        again = out + self._lap_s * (1 + 1 / SHARE[IN]) + TURN_S
        return {c: [self._clock + t for t in ([f, l] if l >= f + again else [min(f, l) if l < f else l])]
                for c, f, l in zip(cars, first, last)}

    def _send(self, i: int) -> bool:
        """Cars whose time has come leave. False if none did."""
        sent = False
        if self._red:
            return sent
        for c in [c for c in self._plans if self.race.out[c]]:
            del self._plans[c]
        for c, times in self._plans.items():
            if not times or times[0] > self._clock or not self.garages.parked[c] or self.race.out[c]:
                continue
            if self._stays(i, c) or self._clock + self._lap_s > self._end + self._lap_s / 2:
                times.pop(0)
            elif self.garages.clear(c):
                times.pop(0)
                sent |= self._leave(i, c)
        return sent

    def _stays(self, i: int, c: int) -> bool:
        """A driver whose time is good enough saves the set."""
        fmt = self.session.format
        if i == len(fmt.minutes) - 1:
            return False
        best = sorted(b for o in self.session.running if (b := self._best(o)) is not None)
        through = len(self.session.running) - fmt.eliminated(len(self.session.cars))[i]
        mine = self._best(c)
        return mine is not None and through < len(best) and mine < best[through] * (1 - SAFE)

    def _best(self, c: int) -> float | None:
        best = self.session._now.best(c)
        return None if best is None else best[0]

    def _leave(self, i: int, c: int) -> bool:
        kind = self._kind(i)
        tyres = self.sets.take(c, kind)
        if tyres is None:
            return False
        fuel = KG_PER_KM * RUN_LAPS * self.drivers.paths.length / 1000 + SPARE_KG
        self._on[c] = tyres
        self.garages.send(c, kind, fuel, (tyres.front, tyres.rear))
        self.drivers.pace[c] = self._pace[c] + COMMIT[max(i - len(self.session.format.minutes), -len(COMMIT))]
        self._mode(c, OUT)
        self.session.left_pits(self._now(), c)
        return True

    def _kind(self, i: int) -> int:
        water = 0.0 if self._sky is None else float(np.median(self._sky.water[0]))
        return WET if water > WET_MM else INTERMEDIATE if water > INTER_MM else self.compounds[i]

    # ---------------------------------------------------------------- on the road

    def _now(self) -> float:
        return max(self._clock, self.session.time)

    def _mode(self, c: int, mode: int) -> None:
        self.control.set_mode(c, mode)
        self.garages.drive(c, "race" if mode == PUSH else "harvest")
        if mode == IN:
            self.garages.calls[c] = self.race.sim.condition.state.compound[c]

    def _step(self, i: int) -> None:
        race, control = self.race, self.control
        control.until = race.t + self._end - self._clock
        race.eligible[:] = (control.mode == PUSH)[:, None]     # the flap may be used freely [R]
        before, parked = race.distance.copy(), self.garages.parked.copy()
        race.step(self.drivers.act())
        control.update()
        self._clock += race.sim.dt
        self._time(i, before)
        for c in np.flatnonzero(self.garages.parked & ~parked):
            self.sets.give_back(c, self._on[c], race.sim.condition)
            self.control.set_mode(c, 0)
        if self._clock > self._end:                            # too late for a lap: in at the next chance
            late = (control.mode == OUT) & ~self.garages.inside
            self.garages.calls[late] = race.sim.condition.state.compound[late]
        lost = race.out & ~self._gone
        self._gone = race.out.copy()
        if lost.any():
            self._stop()

    def _time(self, i: int, before: np.ndarray) -> None:
        race, lap = self.race, self.drivers.paths.length
        after = race.distance
        crossed = (np.floor(after / lap) > np.floor(before / lap)) & ~race.sim.held & ~race.out
        share = (np.ceil(after / lap) - 1 - before / lap) / np.maximum(after - before, 1e-9) * lap
        for c in sorted(np.flatnonzero(crossed), key=lambda c: share[c]):
            moment = self._clock - race.sim.dt * (1 - share[c])
            if self.control.mode[c] == PUSH:
                self._finish_lap(i, c, moment)
                self._mode(c, IN)
            elif self.control.mode[c] == OUT and moment < self._end and not self._red:
                self._began[c], self._strikes[c], self._gap[c] = moment, self.control.warnings[c], self._ahead(c)
                self._mode(c, PUSH)
                self.session.began_lap(max(moment, self.session.time), c)
            elif self.control.mode[c] == OUT:
                self._mode(c, IN)

    def _finish_lap(self, i: int, c: int, moment: float) -> None:
        seconds = float(moment - self._began[c])
        valid = bool(self.control.warnings[c] == self._strikes[c]) and not self._red
        at = max(moment, self.session.time)
        self.session.lap(at, c, seconds + at - moment if valid else seconds, valid)
        self.runs.append(Run(self.session.format.names[i], c, self._on[c], float(self._began[c]), seconds, valid, float(self._gap[c])))

    def _ahead(self, c: int) -> float:
        """s to the nearest car ahead on the road."""
        race = self.race
        way = np.where(self.control.present, self.control.ahead[c] % self.drivers.paths.length, np.inf)
        way[c] = np.inf
        return float(way.min() / max(race.sim.v[c], 1.0))

    # ---------------------------------------------------------------- red flags

    def _stop(self) -> None:
        """A car stands beside the road: everyone comes in, and the clock of the segment stands still [R]."""
        if self._red or self._clock >= self._end:
            return
        self._red, self._stopped = True, self._now()
        self.session.red_flag(self._stopped)
        for c in np.flatnonzero((self.control.mode == PUSH) | (self.control.mode == OUT)):
            self._mode(c, IN)

    def _resume(self) -> None:
        self._red = False
        lost = self._now() + STOP_S - self._stopped
        self._clock = self._stopped + lost
        self._end += lost
        again = self._end - self._clock > LANE_S + self._lap_s / SHARE[OUT]
        self.session.resume(self._clock, again)
        if not again:
            self._end, self._plans = self._clock, {}
            return
        for c, times in self._plans.items():
            times[:] = [t + lost for t in times]
            if not times and self._best(c) is None:        # its lap was lost
                times.append(self._clock + self._rng.uniform(*LAST_LINE))
