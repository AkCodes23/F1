"""Joins the race-condition model (tyres, brakes, fuel, ERS) to the dynamic car of a BatchSim.

Before each control step `apply` turns the condition into the multipliers the physics reads; after it
`update` feeds the powers the physics worked out back into the condition.

Simplifications: the electric motor blends in over the second half of the throttle, with no plan for where on the
lap it helps most, and recovers whenever the driver brakes. Cold discs also weaken the part of rear braking that the motor does.
[1] mercedesamgf1.com "Facts and stats: power unit regulation changes", column 2025
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from f1sim.car.condition import Condition, ConditionParams
from f1sim.car.dynamic import DynamicCar

from .dynamics import COND, FORCE

DRIVELINE = 0.88         # power reaching the road [tuned]: engine plus a lap's share of ERS then average DynamicCar.power
DEPLOY_FROM = 0.5        # throttle at which the motor starts to help; all of it at full throttle [estimate]
MOTOR_ON = 0.95          # share of the motor in the full-throttle power of real qualifying laps, see matched_engine [E]
MGUH_POWER = 54e3        # W sustained [F], to the power of real races on the fit circuits; rated 75 kW [R][1]
ROLLING_SLIP = 0.05      # sliding speed of a driven or braked tyre as a share of road speed [estimate]


def matched_engine(car, params: ConditionParams = ConditionParams()) -> ConditionParams:
    """`params` with an engine that suits the car. The standard car keeps the standard one: drivers know it.

    For another car, DynamicCar.power is what real qualifying laps show at full throttle, engine and motor together. In
    84 laps that power hardly changes along a straight (docs/CALIBRATION.md), so the motor, a sixth of it, must be on
    nearly always. What is left is the engine. The MGU-H feeds the motor directly, as the rules allow."""
    if hasattr(car, "power_unit"):  # a car of other rules brings its own, see car/rules_2026.py
        return car.power_unit(params)
    if car.power == DynamicCar.power:
        return params
    engine = car.power / DRIVELINE - MOTOR_ON * params.mguk_power
    return replace(params, engine_power=params.engine_power + engine - ConditionParams.engine_power,
                   mguh_power=MGUH_POWER, mguh_direct=1.0)


class Wearing:
    def __init__(self, n_cars: int, car, params: ConditionParams | None = None):
        self.condition, self.car = Condition(n_cars, matched_engine(car) if params is None else params), car
        self.setups: list[dict] = [{} for _ in range(n_cars)]
        self._possible = np.ones(n_cars)  # W at the wheels with the throttle fully open, this step
        self.wetness = np.zeros(n_cars)  # 0 dry .. 1 soaked road, set by the weather; cools the tyres
        self._deploy = np.zeros(n_cars)  # share of the motor asked for, this step
        self._flow = 1.0  # share of the full fuel flow that the engine may burn at its speed, see engine_map.py

    def fit(self, c: int, **setup) -> None:
        """Fuel, compound and temperatures (see Condition.reset) the car starts every run with."""
        self.condition.reset(c, **setup)  # raises on a bad value before it is kept
        self.setups[c] = dict(setup)

    def renew(self, c: int) -> None:
        self.condition.reset(c, **self.setups[c])

    @property
    def extra_mass(self) -> np.ndarray:
        return self.condition.outputs.mass - self.car.mass

    def apply(self, cond: np.ndarray, pedal: np.ndarray) -> None:
        """Work the condition into `cond`, in place."""
        out, engine = self.condition.outputs, self._engine_power
        self._deploy = np.clip((pedal - DEPLOY_FROM) / (1 - DEPLOY_FROM), 0, 1)
        self._possible = DRIVELINE * (engine * out.engine_available + self._deploy * out.ers_available)
        for name in ("grip_front", "grip_rear", "brake_front", "brake_rear"):
            cond[:, COND[name]] *= getattr(out, name)
        cond[:, COND["extra_mass"]] += self.extra_mass
        cond[:, COND["power"]] *= self._possible / self.car.power

    def limit_engine(self, cond: np.ndarray, power: np.ndarray, flow: np.ndarray) -> None:
        """After `apply`: the engine alone gives `power` (1 = as `apply` assumed) and burns `flow` of the full fuel flow."""
        lost = DRIVELINE * self._engine_power * self.condition.outputs.engine_available * (1 - power)
        left = self._possible - lost
        cond[:, COND["power"]] *= left / np.maximum(self._possible, 1e-9)
        self._possible, self._flow = left, flow

    def limit_deployment(self, cond: np.ndarray, share: np.ndarray) -> None:
        """After `apply`: let each car use only `share` (0..1) of the motor it asked for."""
        cut = self._deploy * (1 - share)
        left = np.maximum(self._possible - DRIVELINE * cut * self.condition.outputs.ers_available, 0.0)
        cond[:, COND["power"]] *= left / np.maximum(self._possible, 1e-9)
        self._deploy, self._possible = self._deploy - cut, left

    def divert(self, cond: np.ndarray, watts: np.ndarray) -> np.ndarray:
        """After the two above: `watts` of the engine turn the motor instead of the wheels. Returns what was there to take."""
        taken = np.minimum(watts, self._possible / DRIVELINE)
        left = self._possible - DRIVELINE * taken
        cond[:, COND["power"]] *= left / np.maximum(self._possible, 1e-9)
        self._possible = left
        return taken

    def update(self, dt: float, speed, pedal, force: np.ndarray, crossed, active) -> None:
        get = lambda name: force[:, FORCE[name]]
        used = np.where(pedal > 0, np.clip(get("engine_w") / np.maximum(self._possible, 1.0), 0, 1), 0.0)
        ers = np.where(pedal < 0, -1.0, used * self._deploy)
        self.condition.step(
            dt, speed, get("friction_front_w") + ROLLING_SLIP * get("brake_front_w"),
            get("friction_rear_w") + ROLLING_SLIP * (get("brake_rear_w") + get("engine_w")),
            get("brake_front_w"), get("brake_rear_w"), used * self._flow, ers, crossed, active, self.wetness)

    @property
    def _engine_power(self) -> np.ndarray:
        return np.array([p.engine_power for p in self.condition.car_params])
