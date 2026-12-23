"""Cars of different teams in one simulation: BatchSim(..., effects=[CircuitTyres(), Garage(), TeamCars(field_cars(16)), ..., Ride()]).

Without this effect all cars are the same, as in training and in races of trained models. Put it after CircuitTyres, whose tyres it
wears faster or slower, and before Ride, which reads the downforce of each axle. The numbers are in car/team_cars.py.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from f1sim.car.team_cars import HIGH_MPS, LOW_MPS, TeamCar

from .dynamics import COND
from .effects import Effect
from .telemetry import Channel

DRAG, POWER, LIFT_FRONT, LIFT_REAR = (COND[name] for name in ("drag", "power", "lift_front", "lift_rear"))


class TeamCars(Effect):
    def __init__(self, cars: Sequence[TeamCar]):
        self.cars = tuple(cars)
        self._drag, self._power, self._low, self._high = (
            np.array([1 + getattr(car, name) / 100 for car in self.cars]) for name in ("drag", "power", "low", "high"))
        self.downforce = np.ones(len(self.cars))    # share of the standard car's downforce at the present speed

    def bind(self, sim) -> None:
        if len(self.cars) != sim.n_cars:
            raise ValueError(f"{sim.n_cars} cars need as many entries, not {len(self.cars)}")
        if sim.condition is None:
            return
        for c, car in enumerate(self.cars):
            params = sim.condition.car_params[c]
            if car.wear:  # the same sliding wears the tyre as much more
                energy = tuple(e / (1 + car.wear / 100) for e in params.wear_energy)
                sim.condition.set_params(c, replace(params, wear_energy=energy))

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        high = np.clip((sim.v - LOW_MPS) / (HIGH_MPS - LOW_MPS), 0.0, 1.0)
        self.downforce = self._low + (self._high - self._low) * high
        cond[:, LIFT_FRONT] *= self.downforce
        cond[:, LIFT_REAR] *= self.downforce
        cond[:, DRAG] *= self._drag
        cond[:, POWER] *= self._power

    def channels(self) -> tuple[Channel, ...]:
        return (Channel("team_downforce", "aero", "%", "downforce of this team's car against the standard one now",
                        lambda step: 100 * self.downforce),)
