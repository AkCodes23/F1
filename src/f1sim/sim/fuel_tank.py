"""What fuel does besides weighing: BatchSim(..., wearing=True, effects=[..., FuelTank(), Ride()]).

The condition model takes the mass of the fuel off the car as it burns. This effect moves the centre of mass, fore and aft
and in height, and the car's resistance to turning. All of it follows from where the tank is [P]: between the driver's back
and the engine, as the rules demand [R][1], so a little behind the car's centre of mass, on the floor.

A full tank of 110 kg moves the centre of mass 24 mm back, 0.7% of the weight, and raises the moment of inertia by 1%. So a
car with a full tank has a little more load behind and turns in more slowly; it becomes livelier as it empties. The height
hardly changes (3 mm): a full tank is about as high as the rest of the car's mass. Teams keep the place of their tank secret, so
the sizes are estimates and no public data can check them: off by default.

The compiled step has one centre of mass. The moved weight goes through the lift factors, as in Ride, and the turning moment of
the cornering forces about the new centre through `yaw_push`. Not changed: the height that loads the outer wheels (1%).

[R] published, [P] physics, [E] estimate. [1] FIA 2025 Formula 1 Technical Regulations, article 6.1: one tank behind the driver.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY

from .dynamics import COND, FORCE
from .effects import Effect
from .telemetry import Channel

FUEL_DENSITY = 750.0    # kg/m^3 [E]; the rules allow no published range here that matters
SLOW = 10.0             # m/s, below this what counts per unit of air pressure fades out, as in ride.py
SLOPE, BANK, HEAVE, YAW_PUSH = (COND[k] for k in ("slope", "bank", "heave", "yaw_push"))
LIFT_FRONT, LIFT_REAR, AX, AY = COND["lift_front"], COND["lift_rear"], FORCE["ax"], FORCE["ay"]


@dataclass(frozen=True)
class FuelTankParams:
    behind: float = 0.20      # m, middle of the tank behind the centre of mass of the empty car [E]
    area: float = 0.36        # m^2 seen from above: 147 litres are 0.41 m deep [E]
    bottom: float = 0.08      # m above the road [E]
    length: float = 0.50      # m [E]
    width: float = 0.72       # m [E]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or abs(value) > 2 or (f.name != "behind" and value <= 0):
                raise ValueError(f"{f.name} must be a believable number of metres, got {value}")


def centre(fuel, empty: float, height: float, p: FuelTankParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre of mass behind (m) and above (m) that of the car without fuel, whose centre is at `height`, and the moment of
    inertia about the upright axis that the fuel adds (kg m^2)."""
    fuel = np.asarray(fuel, dtype=float)
    share = fuel / (empty + fuel)
    own = fuel * (p.length**2 + p.width**2) / 12
    return share * p.behind, share * (p.bottom + fuel / (2 * FUEL_DENSITY * p.area) - height), own + empty * share * p.behind**2


@njit(cache=True)
def shift_weight(cond, force, v, yaw_rate, yaw_then, mass, behind, above, inertia, usual, wheelbase, lift_area, aero_front, dt):
    """`behind` and the next two: against the car as it was fitted. `usual`: its moment of inertia."""
    for c in range(len(v)):
        weight = mass[c] * max(GRAVITY * np.cos(cond[c, SLOPE]) * np.cos(cond[c, BANK]) + cond[c, HEAVE], 0.0)
        back = (weight * behind[c] + mass[c] * force[c, AX] * above[c]) / wheelbase     # N from the front to the rear axle
        firm = 0.5 * AIR_DENSITY * max(v[c] ** 2, SLOW**2) * lift_area
        cond[c, LIFT_FRONT] -= back / (firm * aero_front)
        cond[c, LIFT_REAR] += back / (firm * (1 - aero_front))
        cond[c, YAW_PUSH] += behind[c] * mass[c] * force[c, AY]
        cond[c, YAW_PUSH] -= inertia[c] / (usual + inertia[c]) * usual * (yaw_rate[c] - yaw_then[c]) / dt
        yaw_then[c] = yaw_rate[c]


class FuelTank(Effect):
    def __init__(self, params: FuelTankParams = FuelTankParams()):
        self.params = params

    def bind(self, sim) -> None:
        if not sim.wearing:
            raise ValueError("FuelTank needs a simulation with wearing=True: only there fuel burns")
        self._yaw_then = np.zeros(sim.n_cars)
        self.behind, self.above, self.inertia = np.zeros((3, sim.n_cars))  # m, m, kg m^2 more than the car as fitted

    def renew(self, sim, c: int) -> None:
        self._yaw_then[c] = 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        car, now = sim.car, sim.condition
        mass = car.mass + cond[:, COND["extra_mass"]]
        fuel = now.state.fuel
        empty = now.outputs.mass - fuel                    # kg of the car alone
        usual = np.maximum(car.mass - empty, 0.0)          # kg of fuel with which the car was fitted
        full, light = (centre(f, empty, car.cg_height, self.params) for f in (fuel, usual))
        self.behind, self.above, self.inertia = (a - b for a, b in zip(full, light))
        shift_weight(cond, sim.force, sim.v, sim.yaw_rate, self._yaw_then, mass, self.behind, self.above, self.inertia,
                     car.yaw_inertia, car.wheelbase, car.lift_area, car.aero_front, sim.dt)

    def channels(self) -> tuple[Channel, ...]:
        return (Channel("weight_front", "chassis", "%", "share of the weight on the front axle at rest",
                        lambda p: 100 * (1 - (p.sim.car.cg_to_front + self.behind) / p.sim.car.wheelbase)),)
