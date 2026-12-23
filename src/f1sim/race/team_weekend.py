"""A weekend as the eight teams drive it: practice, a set-up for each car, qualifying on a shared road, and a race with a formation lap.

    run_weekend(TeamSimulator(entries), event, team_of, laps, seed)      # sessions.py; `python -m f1sim.season new --teams`

What one session leaves is what the next one starts with:
  practice.py     the wings of each team, known as well as one or three sessions allow. They are fixed when qualifying begins (parc ferme),
                  and on a weekend with a sprint once more after the sprint [R].
  qualifying.py   three segments; the set of tyres of every run is one of those that the car has.
  tyre_sets.py    the race can only use what is left.
Who is fast: the car of a team and the gap between its drivers are measured (car/team_cars.py, docs/TEAMS.md). form.py adds what differs from
lap to lap and has a mean of zero, so nothing counts twice. The pace of the entrants of a season is not used here.

[E] what a team learns about its wings from a sprint is worth one more session of practice.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from f1sim.car.condition_params import MEDIUM, SOFT
from f1sim.car.race_car import CORRECTED

from .practice import SESSIONS, Practice
from .realism import GRAND_PRIX
from .roster import driver_gaps, field_cars, line_up
from .sessions import FULL_FIELD, RealSimulator
from .tyre_sets import FOR_QUALIFYING, FOR_SPRINT, TyreSets

PACE = 0.985                # share of the grip that the fastest driver uses, as in full races of this car [F]
PACE_WORTH = 0.26           # % of a lap for each % of the grip, driven on 23 circuits [M]
FINAL_CARS = 8              # in the last segment: 10 of 20 cars [R], for 16 cars
SPRINT_COMPOUNDS = (MEDIUM, MEDIUM, SOFT)       # in sprint qualifying [R]
QUALIFYING_LAPS = 40        # only the size of the tank depends on it


def team_pace(cars: int = FULL_FIELD) -> np.ndarray:
    """Share of the grip that each driver uses. Its car is not in here."""
    return PACE - driver_gaps(cars) / 100 / PACE_WORTH


class TeamSimulator(RealSimulator):
    """`share`: of the real length of the segments of qualifying. `setups`, `sets` and `contests` can be looked at afterwards."""

    def __init__(self, names: Sequence[str] | None = None, share: float = 1.0):
        usual = [row["name"] for row in line_up(FULL_FIELD)]
        if names is not None and list(names) != usual:
            raise ValueError(f"the cars of the teams need the {FULL_FIELD} drivers of the rules, two to a team, in their usual order")
        self.models, self.car, self.share = False, CORRECTED, share
        self.pace, self.setups, self.contests = team_pace(), (), {}
        self.sets: TyreSets | None = None
        self._work: Practice | None = None

    def _policies(self, track: str) -> list:
        return [None] * FULL_FIELD

    # ---------------------------------------------------------------- before qualifying

    def prepare(self, weekend, track: str, seed: int) -> None:
        """Practice, before the first session that counts; after a sprint, what it taught. Then the cars are set up."""
        sprint = "sprint" in weekend.sessions
        if self._work is None:
            self._work = Practice(track, field_cars(FULL_FIELD), seed)
            self.setups = self._work.run(SESSIONS[sprint])
            self.sets = TyreSets(FULL_FIELD, FOR_SPRINT if sprint else FOR_QUALIFYING[False])
        else:
            self.setups = self._work.run(1)
            self.sets.restrict(FOR_QUALIFYING[True])
        for car, setup in enumerate(self.setups):
            weekend.set_up(car, setup.sheet())

    def contest(self, weekend, track: str, seed: int) -> None:
        """The next qualifying of the weekend, with everything that belongs before it."""
        from .full_race import full_race
        from .qualifying import QualifyingContest

        self.prepare(weekend, track, seed)
        name = weekend.next_session
        short = name == "sprint_qualifying"
        rules = weekend.rules.sprint_qualifying if short else weekend.rules.qualifying
        session = weekend.start_qualifying(fmt=replace(rules, final_cars=FINAL_CARS).scaled(self.share))
        realism = replace(GRAND_PRIX, formation_lap=False, rolling_restart=False)
        race = full_race(track, FULL_FIELD, QUALIFYING_LAPS, seed=seed, realism=realism, engine_wear=self.engine_wear, setups=self.setups)
        compounds = SPRINT_COMPOUNDS if short else (SOFT, SOFT, SOFT)
        self.contests[name] = contest = QualifyingContest(race, session, self.pace, self.sets, compounds, seed=seed)
        contest.run()

    # ---------------------------------------------------------------- the race

    def _open(self, track: str, order: Sequence[int], laps: int, seed: int) -> tuple:
        from .full_race import full_race
        from .models import ModelDrivers
        from .red_flag import race_control
        from .saving import Saving

        race = full_race(track, FULL_FIELD, laps, seed=seed, order=order, realism=GRAND_PRIX, engine_wear=self.engine_wear,
                         setups=self.setups or None)
        if self.sets is not None:
            fitted = race.sim.condition.state.compound
            race.pits.boxes.sets[:] = [self.sets.counts(c) for c in range(FULL_FIELD)]
            race.pits.boxes.sets[np.arange(FULL_FIELD), fitted] -= 1
        control = race_control(race)
        drivers = ModelDrivers(race, control, self._policies(track), saving=Saving(race), pace=self.pace, fast=True)
        self._last = race
        return race, control, drivers

    def race(self, track: str, order: Sequence[int], laps: int, seed: int):
        done = super().race(track, order, laps, seed)
        if self.sets is not None:
            for c, left in enumerate(self._last.pits.boxes.sets):
                for kind, had in enumerate(self.sets.counts(c)):
                    for _ in range(had - max(int(left[kind]), 0)):
                        self.sets.take(c, kind)
        return done

