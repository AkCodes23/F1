"""Practice: every team looks for the wings of the weekend, knows them only roughly, and has one or three hours to find out.

    work = Practice("Spielberg", field_cars(16), seed=3); setups = work.run(sessions=3)     # a Setup for each car

What is looked for is the wing level that teams really brought to the circuit (car/wings.py, from the drag of real laps [M]). The fastest
level by this simulator's own plan is often another one (docs/TEAMS.md), because a team also wants to be hard to pass on the straight; so
the real choice counts as the best one, and what the simulator says is how fast laps get worse beside it. Both cars of a team
drive with two levels, a bit more and a bit less wing than the team believes in, and compare the times. Lap times scatter, so three
sessions leave an error too. The laps are not driven here: they are the lap of the plan with the scatter of real drivers.

[R] three sessions of an hour, one on a weekend with a sprint: 2025 Sporting Regulations; the set-up is then fixed (weekend.ParcFerme)
[M] a driver's laps scatter by 0.25% (form.py)
[E] how well a team knows the best level when it arrives, how many laps of a session are good for a comparison, and how far apart the two are
Left out: the balance between the front and the rear wing. By the plan more front wing is always faster, since nothing in it tells
that the car gets nervous, so a search for it would only find that. Brake bias and suspension are not searched for either.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.car.setup import Setup, tuned
from f1sim.car.team_cars import TeamCar
from f1sim.car.wings import wing_level
from f1sim.sim.climate import circuit_weather
from f1sim.sim.expert import plan_for
from f1sim.sim.own_plans import planner, road_under
from f1sim.track.facts import FACTS
from f1sim.track.road import load_road

from .teams import team_count

SESSIONS = {False: 3, True: 1}     # without a sprint and with one [R]


@dataclass(frozen=True)
class PracticeParams:
    first_guess: float = 0.2       # wing levels: error of what a team believes on Friday morning, standard deviation [E]
    apart: float = 0.3             # more and less than the belief, for the two set-ups that are compared [E]
    laps: int = 8                  # of each car in a session that can be compared [E]
    scatter: float = 0.25          # % of a lap [M]
    least_bend: float = 0.15       # % per level squared: a flat curve would send a team far away for nothing [E]

    def __post_init__(self):
        if min(self.first_guess, self.apart, self.scatter, self.least_bend) <= 0 or self.laps < 1:
            raise ValueError("all values must be above zero")


class Practice:
    """`belief`, `unsure`: change of the wing level that each team thinks is best, and its standard error. `bend`: % per level squared."""

    def __init__(self, track: str, cars: Sequence[TeamCar], seed: int = 0, params: PracticeParams = PracticeParams()):
        self.track, self.cars, self.params = track, tuple(cars), params
        self._rng = np.random.default_rng([seed, 21])
        teams = min(team_count(len(cars)), len(cars))
        self.least = -1.0 - wing_level(CARS[CORRECTED], track)       # no smaller wing than the one of Monza
        self.bend = _bends(track, self.cars[:teams], params)
        self.belief = np.maximum(self._rng.normal(0.0, params.first_guess, teams), self.least)
        self.unsure = np.full(teams, params.first_guess)

    def session(self) -> None:
        """Every team compares two set-ups, and moves its belief as far as the result can be trusted."""
        p, teams = self.params, len(self.belief)
        low = np.maximum(self.belief - p.apart, self.least)
        high = np.maximum(self.belief + p.apart, low + p.apart)
        noise = p.scatter * np.sqrt(2.0 / p.laps)                       # of the difference, each car driving half of its laps with either
        slower = self.bend * (high**2 - low**2) + self._rng.normal(0.0, noise, teams)
        found = 0.5 * (low + high) - slower / (2 * self.bend * (high - low))
        error = noise / (2 * self.bend * (high - low))
        trust = self.unsure**2 / (self.unsure**2 + error**2)
        self.belief = np.clip(self.belief + trust * (found - self.belief), self.least, 1.0)
        self.unsure = self.unsure * np.sqrt(1 - trust)

    def run(self, sessions: int) -> tuple[Setup, ...]:
        """The set-up of every car after so many sessions, as a change from the car of the circuit (sim/garage.py)."""
        for _ in range(sessions):
            self.session()
        return self.setups()

    def setups(self) -> tuple[Setup, ...]:
        bias = CARS[CORRECTED].brake_front
        levels = [round(float(self.belief[c % team_count(len(self.cars))]), 3) for c in range(len(self.cars))]
        return tuple(Setup(front_wing=w, rear_wing=w, brake_bias=bias) for w in levels)


def _bends(track: str, teams: Sequence[TeamCar], params: PracticeParams) -> np.ndarray:
    """How fast the lap of each team gets worse beside the best level, from the curve of the plan."""
    air = replace(circuit_weather(track), altitude=FACTS[track].altitude_m)
    car = race_car(CORRECTED, track, air.density)       # the one of full_race.py, whose line is known already
    line = plan_for(track, car, fast=True).line
    under = road_under(load_road(track, car), car, line)
    apart, (speeds_on, limits_of) = params.apart, planner(car)

    def lap(team: TeamCar, level: float) -> float:
        fitted = tuned(car, Setup(level, level, car.brake_front))
        return speeds_on(line, under, limits_of(fitted, team))[2]
    found = []
    for team in teams:
        less, same, more = (lap(team, level) for level in (-apart, 0.0, apart))
        found.append(100 * (less - 2 * same + more) / (2 * same * apart**2))
    return np.maximum(found, params.least_bend)
