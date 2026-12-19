"""Cars with different set-ups in one simulation, and what over-revving costs.

    garage = Garage()
    sim = BatchSim(["Monza"], 22, "f1-2025", wearing=True, effects=[garage])
    garage.fit(3, Setup(front_wing=-0.8, rear_wing=-1.0, brake_bias=0.56))

Put it before Ride in `effects`, which reads the downforce of each axle. The gears come from the car given to BatchSim.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from f1sim.car.setup import Setup, tuned

from .dynamics import COND, DRS_PEDAL, SHIFT_UP_RPM
from .effects import Effect
from .power_unit import PowerUnit
from .telemetry import Channel

RPM_LIMIT = 15000.0       # [R]
OVER_REV_LOSS = 0.04      # share of power lost to friction per 1000 rpm above the usual shift point [E]
JUDGED_AT = (45.0, 75.0)  # m/s between which `grip` compares two set-ups
COLUMNS = tuple(COND[name] for name in ("lift_front", "lift_rear", "drag"))
BRAKE_FRONT, BRAKE_REAR, POWER = COND["brake_front"], COND["brake_rear"], COND["power"]


@njit(cache=True)
def fit_setups(cond, aero, brakes, drs_allowed, drs_zone, track_id, near, actions, rpm):
    """Works set-ups and over-revving into `cond`. `aero` and `brakes` as in Garage.bind."""
    for c in range(len(cond)):
        flap = 1 if drs_allowed[c] and drs_zone[track_id[c], near[c]] and actions[c, 1] > DRS_PEDAL else 0
        for k in range(3):
            cond[c, COLUMNS[k]] *= aero[flap, c, k]
        cond[c, BRAKE_FRONT] *= brakes[c, 0]
        cond[c, BRAKE_REAR] *= brakes[c, 1]
        over = max(rpm[c] - SHIFT_UP_RPM, 0.0) / 1000
        cond[c, POWER] *= 1 - OVER_REV_LOSS * over if rpm[c] < RPM_LIMIT else 0.0


class Garage(Effect):
    """Set-ups last until they are changed; placing a car does not touch them."""

    def bind(self, sim) -> None:
        self._sim, n = sim, sim.n_cars
        standard = Setup(brake_bias=sim.car.brake_front)
        self.setups = [standard] * n
        self.grip = np.ones(n)               # cornering grip against the standard car, for drivers who plan with that one
        self._aero = np.ones((2, n, 3))      # [flap shut or open, car, COLUMNS]
        self._brakes = np.ones((n, 2))       # front, rear

    def fit(self, c: int, setup: Setup) -> None:
        sim, car = self._sim, self._sim.car
        if setup.final_drive != 1.0:
            raise ValueError("all cars of a simulation share their gears: give BatchSim tuned(car, Setup(final_drive=...))")
        new = tuned(car, setup)
        for flap in (0, 1):
            self._aero[flap, c] = np.divide(_aero(new, flap), _aero(car, flap))
        speeds = np.linspace(*JUDGED_AT, 7)
        self.grip[c] = np.mean(new.grip(speeds) / car.grip(speeds))
        self.setups[c] = setup
        unit = next((e for e in sim.effects if isinstance(e, PowerUnit)), None)
        if unit is not None:  # it has its own dial for the same brakes
            unit.set_bias(c, front=setup.brake_bias)
        else:
            self._brakes[c] = setup.brake_bias / car.brake_front, (1 - setup.brake_bias) / (1 - car.brake_front)

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        fit_setups(cond, self._aero, self._brakes, sim.drs_allowed, sim._drs, sim.track_id, sim.near, actions, sim.rpm)

    def channels(self) -> tuple[Channel, ...]:
        setting = lambda name, scale=1.0: lambda p: np.array([scale * getattr(s, name) for s in self.setups])
        listed = (
            Channel("wing_front", "set-up", "", "front wing, -1 least to 1 most downforce", setting("front_wing")),
            Channel("wing_rear", "set-up", "", "rear wing, -1 least to 1 most downforce", setting("rear_wing")),
            Channel("setup_grip", "set-up", "%", "cornering grip of this set-up against the standard one",
                    lambda p: 100 * self.grip),
            Channel("aero_balance", "aero", "%", "share of the downforce on the front axle", self._balance),
        )
        if any(isinstance(e, PowerUnit) for e in self._sim.effects):
            return listed  # it reports the brake bias, which the driver may have changed since
        return (*listed, Channel("brake_bias", "brakes", "%", "share of braking asked of the front axle",
                                 setting("brake_bias", 100)))

    def _balance(self, step) -> np.ndarray:
        sim = step.sim
        flap = np.asarray(sim.drs, dtype=int)
        standard = np.array([_aero(sim.car, 0), _aero(sim.car, 1)])
        made = (standard[flap] * self._aero[flap, np.arange(sim.n_cars)])[:, :2]
        return 100 * made[:, 0] / made.sum(axis=1)


def _aero(car, flap: int) -> tuple[float, float, float]:
    """m^2: downforce of the front and rear axle, and drag."""
    rear = car.lift_area * (1 - car.aero_front)
    return (car.lift_area * car.aero_front, rear * (car.drs_rear_lift if flap else 1.0),
            car.drag_area * (car.drs_drag if flap else 1.0))
