"""Cars as plain parameters. Add an entry to CARS to get a new car; nothing else changes."""
from __future__ import annotations

from dataclasses import dataclass, astuple

import numpy as np

from .dynamic import GRAVITY, DynamicCar
from .rules_2026 import from_2025


@dataclass(frozen=True)
class CarParams:
    """Kinematic bicycle with a grip envelope. There is no tyre, suspension or weight transfer.

    grip(v) = grip_base + grip_aero * v^2, capped at grip_max. It limits cornering, braking and
    traction together (friction circle).
    """
    # The order of these fields is the order the compiled kernel unpacks them in.
    wheelbase: float       # m
    max_steer: float       # rad
    steer_rate: float      # rad/s at the road wheels
    power_per_mass: float  # W/kg
    drag: float            # 1/m, deceleration = drag * v^2
    rolling: float         # m/s^2
    grip_base: float       # m/s^2
    grip_aero: float       # 1/m
    grip_max: float        # m/s^2
    traction: float        # share of grip usable for acceleration (rear-wheel drive)
    length: float          # m, drawing only
    width: float           # m, drawing only

    dynamic = False  # not a field: tells BatchSim which model to run

    def array(self) -> np.ndarray:
        return np.array(astuple(self), dtype=np.float64)

    def grip(self, v):
        return np.minimum(self.grip_base + self.grip_aero * np.square(v), self.grip_max)

    def speeding_up(self, v, free):
        """Full-throttle acceleration when `free` (0..1) of the grip is left over from cornering."""
        return min(self.power_per_mass / max(v, 1.0), self.traction * self.grip(v) * free) - self.drag * v**2 - self.rolling

    def slowing_down(self, v, free):
        return self.grip(v) * free + self.drag * v**2


CARS: dict[str, CarParams | DynamicCar] = {
    # Simple cars: round figures chosen to match publicly known performance, not measured data.
    # 2019-20 era: about 340 km/h, 100 km/h in 2.6 s, about 5 g cornering at speed
    "f1": CarParams(3.6, 0.35, 1.2, 950.0, 0.00110, 0.15, 1.75 * GRAVITY, 0.0056, 5.2 * GRAVITY, 0.62, 5.6, 2.0),
    "gt3": CarParams(2.6, 0.45, 1.2, 310.0, 0.00125, 0.15, 1.45 * GRAVITY, 0.0012, 2.2 * GRAVITY, 0.60, 4.6, 2.0),
    # Dynamic car of the 2022-2025 rules, checked against real laps.
    "f1-2025": DynamicCar(),
    # The same car with tyres, brakes, power, drag, flap and traction measured again (docs/CALIBRATION.md). A car of its own:
    # drivers trained with "f1-2025" and their results belong to that one.
    "f1-2025-calibrated": DynamicCar(mu_front=2.06, mu_rear=2.24, power=625e3, drag_area=1.40, drs_drag=0.78, traction=0.85,
                                      brake_grip=0.774),
}
CARS["f1-2026"] = from_2025(CARS["f1-2025-calibrated"])  # the rules of 2026, see rules_2026.py


class HillsAlong:
    """Slope, crest and bank of a Road at the points of a racing Line."""

    def __init__(self, road, line):
        at = lambda values: np.interp(line.station_s, road.track.s, values, period=road.track.length)
        self.slope, self.crest, self.bank = at(road.slope), at(road.crest), at(road.bank)


def speed_profile(track, car, flap=None, hills=None, motor=None) -> tuple[np.ndarray, np.ndarray, float]:
    """Fastest possible (speed, acceleration, lap time) along a Track's centreline or along a racing Line.

    For the dynamic car only: `flap` is where DRS is open, one bool per station, and `hills` has slope,
    crest and bank per station (a Road, or HillsAlong a line). `motor`, for a Car2026: see its `speeding_up`.
    """
    k = np.abs(track.curvature)
    n = len(k)
    ds = np.append(np.diff(track.s), track.length - track.s[-1])
    slope = np.zeros(n) if hills is None else GRAVITY * np.sin(hills.slope)

    def grip(i, v):
        return car.grip(v) if hills is None else car.grip_on_hill(v, hills.crest[i], hills.bank[i], track.curvature[i])

    every = slice(None)
    v = np.full(n, 120.0)
    for _ in range(30):  # grip depends on speed, so solve v^2 k = grip(v) by iteration
        v = np.minimum(120.0, 0.5 * (v + np.sqrt(grip(every, v) / np.maximum(k, 1e-6))))

    def push(i):
        if motor is not None:
            return car.speeding_up(v[i], spare(i), flap is not None and flap[i], motor[i]) - slope[i]
        return (car.speeding_up(v[i], spare(i), flap[i]) if flap is not None else car.speeding_up(v[i], spare(i))) - slope[i]

    def spare(i):
        return np.sqrt(max(0.0, 1 - (v[i] ** 2 * k[i] / grip(i, v[i])) ** 2))

    for i in range(2 * n):  # two laps so the result is periodic
        a, b = i % n, (i + 1) % n
        v[b] = min(v[b], np.sqrt(max(1.0, v[a] ** 2 + 2 * push(a) * ds[a])))
    for i in range(2 * n, 0, -1):
        a, b = (i - 1) % n, i % n
        v[a] = min(v[a], np.sqrt(v[b] ** 2 + 2 * max(0.0, car.slowing_down(v[b], spare(b)) + slope[b]) * ds[a]))
    following = np.roll(v, -1)
    return v, (following**2 - v**2) / (2 * ds), float(np.sum(2 * ds / (v + following)))
