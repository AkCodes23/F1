"""A fast stint model: what the tyres feel over the car's own lap of a circuit, and what their grip is worth in seconds.

    lap = race_lap("Sakhir", car)                 friction of every axle along one lap at race pace
    run = stint(lap, for_circuit("Sakhir"), 25)   the three slicks for 25 laps, per lap
    lap.seconds(run.grip)                         lap times

No car is driven: the ideal lap (car.params.speed_profile) on the fastest line, by a driver who uses only `effort` of the grip
but all of the engine, is repeated. So there is no traffic, no driver who spares his tyres and no track that gains grip. Forces and slip follow sim/dynamics.py [P].
[P] physics, [E] estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numba import njit

from f1sim.car.condition import HARD, MEDIUM, SOFT, Condition, ConditionParams
from f1sim.car.condition_kernel import Inputs, step_all
from f1sim.car.dynamic import COMBINED_CAP, GRAVITY, DynamicCar
from f1sim.car.params import HillsAlong, speed_profile
from f1sim.track.fast_line import cached_fast_line, lap_time
from f1sim.track.road import load_road

from .wearing import ROLLING_SLIP

DT = 0.05                  # s, as the simulator's control step
RACE_FUEL = 55.0           # kg, half a tank: the mean of a race
EFFORT = 0.87              # share of the grip that a driver uses in the race [E]; laps get about 4% longer
GRIPS = np.linspace(0.70, 1.10, 9)  # at which the lap time is worked out
FRICTION_BY_GRIP = 1.5      # force goes with grip and speed in a corner with its root [P]
SLICKS = (SOFT, MEDIUM, HARD)


@dataclass(frozen=True, eq=False)
class RaceLap:
    speed: np.ndarray           # m/s, every DT
    friction_front: np.ndarray  # W
    friction_rear: np.ndarray
    used: np.ndarray            # share of the cornering limit in use, 0..1
    times: np.ndarray           # s of the ideal lap at each of GRIPS

    def seconds(self, grip):
        return np.interp(grip, GRIPS, self.times)


class Stint(NamedTuple):
    """Arrays are (laps, 3): soft, medium, hard."""
    grip: np.ndarray            # mean of both axles where the tyres are worked hard
    wear: np.ndarray            # of the more worn axle, at the end of the lap
    aged: np.ndarray            # likewise
    grain: np.ndarray
    surface: np.ndarray         # C, mean over the lap, (laps, 3, 2): front, rear
    core: np.ndarray


def scaled_grip(car: DynamicCar, share: float) -> DynamicCar:
    """`car` with exactly `share` of its tyre forces: the load term has to shrink with the rest."""
    return replace(car, mu_front=car.mu_front * share, mu_rear=car.mu_rear * share, mu_load=car.mu_load * share)


def slip_at(car: DynamicCar, share) -> np.ndarray:
    """Slip angle (rad) at which a tyre makes this share of its peak force."""
    slip = np.linspace(0, 0.3, 1500)
    k = car.tyre_b * slip
    made = np.sin(car.tyre_c * np.arctan(k - car.tyre_e * (k - np.arctan(k))))
    top = int(np.argmax(made)) + 1
    return np.interp(share, made[:top], slip[:top])


def peak_slip(car: DynamicCar) -> float:
    return float(slip_at(car, 1.0))


def race_lap(circuit: str, car: DynamicCar, effort: float = EFFORT, fuel: float = RACE_FUEL) -> RaceLap:
    if not 0.5 < effort <= 1:
        raise ValueError(f"effort must be above 0.5 and at most 1, got {effort}")
    road, loaded = load_road(circuit, car), replace(car, mass=car.mass + fuel)
    line = cached_fast_line(road, car)
    hills = HillsAlong(road, line)
    shut = np.zeros(len(line.station_s), dtype=bool)  # the flap, for most of a race
    v, accel, _ = speed_profile(line, scaled_grip(loaded, effort), shut, hills)
    along = (accel + GRAVITY * np.sin(hills.slope)) * loaded.mass + loaded.drag_force(v)
    lean = np.sin(hills.bank)  # a banked road carries part of the car round the bend, and presses it down [P]
    side, pressed = np.abs(line.curvature * v**2 + GRAVITY * lean), GRAVITY * (np.cos(hills.bank) - 1) - line.curvature * v**2 * lean
    front, rear, used = _friction(loaded, v, side, along, pressed)
    step = np.full(len(v), line.length / len(v))
    at = np.concatenate([[0.0], np.cumsum(step / v)[:-1]])
    grid = np.arange(0.0, at[-1] + step[-1] / v[-1], DT)
    times = [lap_time(road, scaled_grip(loaded, g), line) for g in GRIPS]
    return RaceLap(*(np.interp(grid, at, x) for x in (v, front, rear, used)), np.array(times))


def _friction(car: DynamicCar, v, lateral, along, pressed=0.0):
    """Watts lost in each axle's contact patches, and how hard the corner is taken. `lateral`: m/s^2 that the tyres give,
    `pressed`: m/s^2 that the shape of the road adds to gravity."""
    shares = 1 - car.cg_to_front / car.wheelbase, car.cg_to_front / car.wheelbase
    loads = [load + car.mass * pressed * share for load, share in zip(car.axle_loads(v, along / car.mass), shares)]
    braking, driving = np.maximum(-along, 0.0), np.maximum(along, 0.0)
    lost = []
    for mu, load, share, brakes, drives in zip((car.mu_front, car.mu_rear), loads, shares,
                                               (car.brake_front, 1 - car.brake_front), (0.0, 1.0)):
        grip, push = np.maximum(car.axle_grip(mu, load, lateral), 1.0), brakes * braking + drives * driving
        most = np.where(along < 0, car.brake_grip, car.traction) * grip
        free = np.sqrt(1 - (COMBINED_CAP * np.minimum(push / most, 1.0)) ** 2)
        side = car.mass * lateral * share
        slip = slip_at(car, np.minimum(side / (grip * free), 1.0))
        lost.append((side * np.sin(slip) + ROLLING_SLIP * push) * v)
    return *lost, np.minimum(lateral / (car.grip(v) * sum(loads) / sum(car.axle_loads(v))), 1.0)


def stint(lap: RaceLap, params: ConditionParams, laps: int, tyre_temp: float | None = None) -> Stint:
    """The three slicks from new over `laps` laps. With `tyre_temp` they start at that temperature instead of their blankets'."""
    cond = Condition(len(SLICKS), params)
    for car, kind in enumerate(SLICKS):
        cond.reset(car, compound=kind, tyre_temp=tyre_temp)
    weight = lap.used**2 / np.sum(lap.used**2)
    rows, grip = [], np.ones(len(SLICKS))
    for _ in range(laps):
        rows.append(_one_lap(cond, lap, weight, grip**FRICTION_BY_GRIP))
        grip = rows[-1][0]
    grip, surface, core, wear, aged, grain = (np.array(column) for column in zip(*rows))
    return Stint(grip, wear, aged, grain, surface, core)


def _one_lap(cond: Condition, lap: RaceLap, weight, effort):
    """`effort`: friction of each car as a share of the lap's, because a tyre without grip cannot be pushed as hard."""
    s, idle, share = cond.state, np.zeros(3), effort * np.ones(3)
    grip, surface, core = np.zeros(3), np.zeros((3, 2)), np.zeros((3, 2))
    inputs = Inputs(*(np.zeros(3) for _ in Inputs._fields))
    drive_lap(DT, lap.speed, lap.friction_front, lap.friction_rear, weight, share, idle > 0, inputs, s, cond.outputs, cond._table,
              grip, surface, core)
    worst = [np.maximum(a, b) for a, b in ((s.wear_front, s.wear_rear), (s.aged_front, s.aged_rear), (s.grain_front, s.grain_rear))]
    return grip, surface, core, *worst


@njit(cache=True, error_model="numpy")
def drive_lap(dt, speed, front, rear, weight, effort, crossed, inputs, s, o, table, grip, surface, core):
    """The lap in one compiled loop. Adds to `grip`, `surface` and `core`, which start at zero."""
    n, active = len(speed), np.ones(len(effort), dtype=np.bool_)
    for i in range(n):
        inputs.speed[:] = speed[i]
        for c in range(len(effort)):
            inputs.friction_front[c], inputs.friction_rear[c] = effort[c] * front[i], effort[c] * rear[i]
            crossed[c] = i == 0
        step_all(dt, inputs, crossed, active, s, o, table)
        for c in range(len(effort)):
            grip[c] += weight[i] * 0.5 * (o.grip_front[c] + o.grip_rear[c])
            surface[c, 0] += s.surface_front[c] / n
            surface[c, 1] += s.surface_rear[c] / n
            core[c, 0] += s.core_front[c] / n
            core[c, 1] += s.core_rear[c] / n
