"""Race-distance effects for many cars at once: tyres, brakes, fuel and ERS.

Call `step` once per control step. How to use the answers:
  * tyre grip on an axle    *= grip_front / grip_rear
  * brake torque on an axle *= brake_front / brake_rear
  * engine power            *= engine_available (1, fading to 0 as the tank runs dry)
  * drivetrain power        += ers_drive_power
The `brake_rear` power passed in is the whole rear-axle demand. Under harvest the MGU-K takes up to
120 kW of it and only the rest heats the discs, so do NOT take the harvested power off the car again.
Multipliers, mass and the *_available values describe the car AFTER the step, so use them in the next one.
Flows and powers describe the step itself.
`ers_power` is the signed MGU-K total: + deploying, - harvesting (from brakes and engine).
"""
from __future__ import annotations

import numpy as np

from .condition_kernel import Inputs, Outputs, State, refresh, step_all
from .condition_params import COMPOUNDS, HARD, INTERMEDIATE, MEDIUM, SOFT, WET, ConditionParams

__all__ = ["Condition", "ConditionParams", "Outputs", "State", "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class Condition:
    """`state` and `outputs` are namedtuples of flat arrays, one entry per car."""

    def __init__(self, n_cars: int, params: ConditionParams = ConditionParams()):
        if n_cars < 1:
            raise ValueError("n_cars must be at least 1")
        self.n_cars = n_cars
        self.car_params = [params] * n_cars
        self._table = np.repeat(params.record(), n_cars)
        self.state = State(*(np.zeros(n_cars, np.int64 if name == "compound" else np.float64)
                             for name in State._fields))
        self.outputs = Outputs(*(np.zeros(n_cars) for _ in Outputs._fields))
        self._inputs = Inputs(*(np.zeros(n_cars) for _ in Inputs._fields))
        self._crossed = np.zeros(n_cars, np.bool_)
        self._active = np.ones(n_cars, np.bool_)
        self.reset(slice(None))

    def set_params(self, car_index, params: ConditionParams) -> None:
        """Give some cars their own parameters (for randomisation). Call `reset` on them afterwards."""
        for c in self._cars(car_index):
            self.car_params[c] = params
            self._table[c] = params.record()[0]

    def reset(self, car_index, fuel=None, compound=MEDIUM, tyre_temp=None, brake_temp=None, charge=None) -> None:
        """Start of a run. Defaults: full tank, tyres as warm as the rules allow, warm discs, full store."""
        for c in self._cars(car_index):
            p, s = self.car_params[c], self.state
            fuel_c = _within("fuel", p.max_fuel if fuel is None else fuel, 0, p.max_fuel)
            disc = _within("brake_temp", p.disc_start_temp if brake_temp is None else brake_temp, -50, 1500)
            store = _within("charge", p.store_capacity if charge is None else charge, 0, p.store_capacity)
            self._fit_tyres(c, compound, tyre_temp)
            s.fuel[c], s.charge[c] = fuel_c, store
            s.disc_front[c] = s.disc_rear[c] = disc
            s.deployed[c] = s.harvested[c] = 0.0
            for values in self.outputs:
                values[c] = 0.0  # no flows or powers yet; refresh fills in the rest
            refresh(c, s, self.outputs, self._table)

    def pit_stop(self, car_index, compound, tyre_temp=None) -> None:
        """Fit new tyres. Fuel, brakes and ERS stay as they are: refuelling is not allowed."""
        for c in self._cars(car_index):
            self._fit_tyres(c, compound, tyre_temp)
            refresh(c, self.state, self.outputs, self._table)

    def wear_in(self, car_index, front: float, rear: float) -> None:
        """Tyres that have been driven on already: 0 new, 1 at the end of a normal stint."""
        for c in self._cars(car_index):
            self.state.wear_front[c], self.state.wear_rear[c] = _within("wear", front, 0, 2), _within("wear", rear, 0, 2)
            refresh(c, self.state, self.outputs, self._table)

    def step(self, dt: float, speed, friction_front, friction_rear, brake_front, brake_rear,
             engine, ers, crossed_line=False, active=True, wetness=0.0) -> Outputs:
        """Advance active cars by dt seconds. Each input is one number or one value per car.

        speed m/s; friction_* W lost by sliding tyres; brake_* W demanded; engine 0..1; ers -1..+1.
        wetness 0 dry road .. 1 thoroughly wet: water cools the tyres and slows their wear. What it does to
        grip is not in here.
        Returns the live output arrays, which the next call overwrites.
        """
        if not (np.isfinite(dt) and dt > 0):
            raise ValueError("dt must be a positive number of seconds")
        given = (speed, friction_front, friction_rear, brake_front, brake_rear, engine, ers, wetness)
        for buffer, values in zip(self._inputs, given):
            np.copyto(buffer, values)
        np.copyto(self._crossed, crossed_line)
        np.copyto(self._active, active)
        step_all(float(dt), self._inputs, self._crossed, self._active, self.state, self.outputs, self._table)
        return self.outputs

    def _cars(self, car_index) -> np.ndarray:
        return np.atleast_1d(np.arange(self.n_cars)[car_index])

    def _fit_tyres(self, c, compound, tyre_temp) -> None:
        kind = COMPOUNDS.get(compound, compound)
        if kind not in COMPOUNDS.values():
            raise ValueError(f"unknown compound {compound!r}")
        temp = _within("tyre_temp", self._warmed(c, kind) if tyre_temp is None else tyre_temp, -50, 300)
        s = self.state
        s.surface_front[c] = s.surface_rear[c] = s.core_front[c] = s.core_rear[c] = temp
        s.grain_front[c] = s.grain_rear[c] = s.aged_front[c] = s.aged_rear[c] = 0.0
        s.wear_front[c] = s.wear_rear[c] = s.tyre_distance[c] = s.tyre_laps[c] = 0.0
        s.compound[c] = kind

    def _warmed(self, c, kind) -> float:
        """Temperature of a set that comes out of its blankets; wets have none."""
        p = self.car_params[c]
        return {INTERMEDIATE: p.intermediate_blanket_temp, WET: p.air_temp}.get(kind, p.blanket_temp)


def _within(name, value, low, high) -> float:
    if not low <= value <= high:  # also catches NaN
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return float(value)
