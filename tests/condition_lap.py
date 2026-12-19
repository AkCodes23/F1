"""Test helper: turn the recorded Spielberg lap into inputs for the race-condition model."""
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from f1sim.car.dynamic import AIR_DENSITY
from f1sim.car.params import CARS

LAP_CSV = Path(__file__).parents[1] / "data" / "reference" / "Spielberg.csv"
LAP_LENGTH = 4318.0  # m, official Red Bull Ring length; the file holds a little more than one lap
DT = 0.05
# Estimates used only to turn the recording into powers.
MASS = 850.0           # kg, part-fuelled race car
DRAG = 0.5 * AIR_DENSITY * CARS["f1-2025"].drag_area / MASS  # 1/m
PACE = 0.95            # race speed as a share of the recorded qualifying speed
ROLLING_SLIP = 0.05    # as in f1sim/sim/wearing.py
FRONT_BRAKING = 0.57
FRONT_CORNERING = 0.46
MAX_LATERAL = 50.0     # m/s^2, trims noise in the derived curvature


class Lap(NamedTuple):
    speed: np.ndarray
    friction_front: np.ndarray
    friction_rear: np.ndarray
    brake_front: np.ndarray
    brake_rear: np.ndarray
    engine: np.ndarray
    ers: np.ndarray


def slip_angle(lateral, speed):
    """Slip angle at which the dynamic car's tyres corner this hard."""
    car, slip = CARS["f1-2025"], np.linspace(0, 0.12, 400)
    k = car.tyre_b * slip
    share = np.sin(car.tyre_c * np.arctan(k - car.tyre_e * (k - np.arctan(k))))
    top = np.argmax(share) + 1
    used = np.minimum(lateral / np.array([car.grip(v) for v in speed]), 0.99)
    return np.interp(used, share[:top], slip[:top])


def spielberg_lap() -> Lap:
    with open(LAP_CSV) as f:
        rows = np.array([[float(x) for x in row] for row in list(csv.reader(f))[1:]])
    t = rows[:, 0] / PACE
    grid = np.arange(t[0], t[-1], DT)
    speed, throttle, x, y = (np.interp(grid, t, rows[:, i]) for i in (1, 4, 7, 8))
    speed = gaussian_filter1d(speed * PACE / 3.6, 3)
    x, y = gaussian_filter1d(x, 5), gaussian_filter1d(y, 5)
    dx, dy = np.gradient(x, DT), np.gradient(y, DT)
    turn = np.gradient(np.unwrap(np.arctan2(dy, dx)), DT)
    lateral = np.minimum(np.abs(turn) * speed, MAX_LATERAL)
    tyre_accel = np.gradient(speed, DT) + DRAG * speed**2  # what the tyres must supply
    braking, driving = np.maximum(-tyre_accel, 0), np.maximum(tyre_accel, 0)
    sliding = lateral * np.sin(slip_angle(lateral, speed))
    front = FRONT_CORNERING * sliding + ROLLING_SLIP * FRONT_BRAKING * braking
    rear = (1 - FRONT_CORNERING) * sliding + ROLLING_SLIP * ((1 - FRONT_BRAKING) * braking + driving)
    ers = np.where(braking > 1.0, -1.0, np.where((throttle > 95) & (speed < 80), 1.0, 0.0))
    lap = Lap(speed, MASS * front * speed, MASS * rear * speed,
              FRONT_BRAKING * MASS * braking * speed, (1 - FRONT_BRAKING) * MASS * braking * speed,
              throttle / 100, ers)
    steps = int(np.searchsorted(np.cumsum(speed) * DT, LAP_LENGTH))
    return Lap(*(channel[:steps] for channel in lap))
