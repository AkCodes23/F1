"""Speeds that a car of its own team and set-up can plan with, on lines that all cars share.

The plans of sim/expert.py belong to the car of the simulation. Cars that differ by a few percent use the same line, but reach
other speeds on it: with the plan of another car a stronger one would lift on the straight, and a weaker one would run wide.
Compiled, because a race asks for some 300 of them (16 cars, three paths, seven levels of grip).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from f1sim.car.team_cars import SAME, TeamCar
from f1sim.track.fast_line import _conditions, _fastest, _Limits

from . import limit_plan
from .limit_plan import is_sharp


def limits_of(car, team: TeamCar = SAME) -> _Limits:
    """`car` with what its team makes of it, as tables over whole m/s."""
    ends = _ends(car, team, _Limits.of)
    return ends[0] if len(ends) == 1 else _Limits(_between(ends, team), ends[0].power, ends[0].lift)


def sharp_limits_of(car, team: TeamCar = SAME) -> limit_plan.Limits:
    """The same for a car whose driver plans by limit_plan.py."""
    ends = _ends(car, team, limit_plan.limits_of)
    return ends[0] if len(ends) == 1 else replace(ends[0], table=_between(ends, team))


def _ends(car, team: TeamCar, of) -> list:
    """Limits with the downforce that the team has at low speed and at high speed; one entry where it makes no difference."""
    car = replace(car, drag_area=car.drag_area * (1 + team.drag / 100), power=car.power * (1 + team.power / 100))
    if team.low == team.high == 0:
        return [of(car)]
    return [of(replace(car, lift_area=car.lift_area * (1 + share / 100))) for share in (team.low, team.high)]


def _between(ends: list, team: TeamCar) -> np.ndarray:
    speeds, same = np.arange(ends[0].table.shape[1], dtype=float), team.low == team.high
    high = 0.0 if same else (100 * (team.downforce(speeds) - 1) - team.low) / (team.high - team.low)
    return ends[0].table * (1 - high) + ends[1].table * high


def fit_plans(expert, road, cars, teams) -> None:
    """Give every car the speeds that its own car can plan with. `cars`: a DynamicCar for each (its set-up in it), `teams`: a TeamCar
    for each. The lines, and what is planned across the road, stay those of the car of the simulation."""
    kinds = {}
    for pair in zip(cars, teams):
        kinds.setdefault(pair, len(kinds))
    paths = [(plan.line, road_under(road, cars[0], plan.line)) for plan in expert.plans]
    size = expert._x.shape[1]
    speeds, accels = np.zeros((2, len(expert.margins), len(kinds) * len(paths), size))
    speeds_of, limits_for = planner(cars[0])
    for (car, team), kind in kinds.items():
        limits = limits_for(car, team)
        for i, shares in enumerate(expert.margins):
            for k, (line, under) in enumerate(paths):
                v, a, _ = speeds_of(line, under, limits, shares[k])
                row = kind * len(paths) + k
                speeds[i, row], accels[i, row] = np.resize(v, size), np.resize(a, size)
    expert.own = np.array([kinds[pair] for pair in zip(cars, teams)]) * len(paths), speeds, accels


def planner(car):
    """(speeds on a line, limits of a car) as the driver of this car plans."""
    return (sharp_speeds_on, sharp_limits_of) if is_sharp(car) else (speeds_on, limits_of)


def road_under(road, car, line) -> np.ndarray:
    """Slope, crest, bank and DRS zone at the points of a line, the same for every car."""
    flap, hills = _conditions(road, car, line)
    return np.column_stack([hills.slope, hills.crest, hills.bank, flap.astype(float)])


def speeds_on(line, under: np.ndarray, limits: _Limits, grip: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """(speed, acceleration, seconds) of the fastest lap on a line with this share of the grip, as `speed_profile` gives them."""
    table = limits.table.copy()
    table[:3] *= grip
    ds = np.append(np.diff(line.s), line.length - line.s[-1])
    v = _fastest(line.curvature, ds, under, table, limits.power, limits.lift)[0]
    after = np.roll(v, -1)
    return v, (after**2 - v**2) / (2 * ds), float(np.sum(2 * ds / (v + after)))


def sharp_speeds_on(line, under: np.ndarray, limits: limit_plan.Limits, grip=1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """`speeds_on` by limit_plan.py. `grip`: one share or one for each point of the line."""
    ds, n = np.append(np.diff(line.s), line.length - line.s[-1]), len(line.s)
    return limit_plan.profile(np.asarray(line.curvature, dtype=float), ds, under[:, [1, 2, 0, 3]],
                              np.broadcast_to(np.asarray(grip, dtype=float), n).copy(), limits.table, limits.slip, limits.power, limits.lift)
