"""A smooth way from one path to another.

A driver who aims at a new line at once turns the wheel in one step. With the rear tyres busy accelerating, as on every
wet straight, that is enough to spin. Here the car follows a curve that starts where it is, moving as it moves, and
ends on the new path: a polynomial of the fifth degree [P], which takes longer the less grip there is.
"""
from __future__ import annotations

import numpy as np

SIDE_SHARE = 0.12              # share of the grip used to move over [E]; with CAREFUL the fewest spins of four settings
LEAST_S, MOST_S = 0.8, 3.0     # s that it takes [E]
CAREFUL = 0.85                 # share of the traction a driver accelerates with meanwhile [E]
PEAK = 5.77                    # highest sideways acceleration of such a curve, times (time^2 / distance) [P]


def change_path(away, drift, lasts, t) -> np.ndarray:
    """Distance from the new path (m), its rate (m/s) and acceleration (m/s^2) after t of `lasts` seconds."""
    u = np.minimum(t / lasts, 1.0)
    place = away * (1 - 10 * u**3 + 15 * u**4 - 6 * u**5) + drift * lasts * (u - 6 * u**3 + 8 * u**4 - 3 * u**5)
    rate = away / lasts * (-30 * u**2 + 60 * u**3 - 30 * u**4) + drift * (1 - 18 * u**2 + 32 * u**3 - 15 * u**4)
    push = away / lasts**2 * (-60 * u + 180 * u**2 - 120 * u**3) + drift / lasts * (-36 * u + 96 * u**2 - 60 * u**3)
    return np.array([place, rate, push])


class Easing:
    def __init__(self, n_cars: int):
        self.lasts, self._t = np.full(n_cars, LEAST_S), np.full(n_cars, MOST_S)
        self._away, self._drift = np.zeros(n_cars), np.zeros(n_cars)

    @property
    def throttle(self) -> np.ndarray:
        """Share of the traction to accelerate with: a tyre that pushes with all it has cannot steer as well."""
        return np.where(self._t < self.lasts, CAREFUL, 1.0)

    def start(self, cars: np.ndarray, away: np.ndarray, drift: np.ndarray, grip: np.ndarray) -> None:
        """`cars` (bool) change path now: they are `away` m left of the new one and move away from it at `drift` m/s.
        `grip` in m/s^2."""
        lasts = np.clip(np.sqrt(PEAK * np.abs(away) / (SIDE_SHARE * grip)), LEAST_S, MOST_S)
        self.lasts, self._t = np.where(cars, lasts, self.lasts), np.where(cars, 0.0, self._t)
        self._away, self._drift = np.where(cars, away, self._away), np.where(cars, drift, self._drift)

    def step(self, dt: float) -> np.ndarray:
        """Where the cars should be now beside their path, as `change_path`; zeros for a car that is there."""
        now = np.where(self._t < self.lasts, change_path(self._away, self._drift, self.lasts, self._t), 0.0)
        self._t = self._t + dt
        return now
