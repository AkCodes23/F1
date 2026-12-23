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
EDGE_ROOM_M = 1.2              # from a car's middle to an edge without kerb: 0.8 to its tyres, the rest for its tail [E]
BLEND_M = 40.0                 # over which a car moves away from such an edge [E]
BACK_MPS = 2.0                 # m/s at which a target beyond the edge is brought back [E]
PEAK = 5.77                    # highest sideways acceleration of such a curve, times (time^2 / distance) [P]


def change_path(away, drift, lasts, t) -> np.ndarray:
    """Distance from the new path (m), its rate (m/s) and acceleration (m/s^2) after t of `lasts` seconds."""
    u = np.minimum(t / lasts, 1.0)
    place = away * (1 - 10 * u**3 + 15 * u**4 - 6 * u**5) + drift * lasts * (u - 6 * u**3 + 8 * u**4 - 3 * u**5)
    rate = away / lasts * (-30 * u**2 + 60 * u**3 - 30 * u**4) + drift * (1 - 18 * u**2 + 32 * u**3 - 15 * u**4)
    push = away / lasts**2 * (-60 * u + 180 * u**2 - 120 * u**3) + drift / lasts * (-36 * u + 96 * u**2 - 60 * u**3)
    return np.array([place, rate, push])



def keep_on_road(place, left, right, kerb, step: float, kept=None) -> np.ndarray:
    """(3, n): how far to drive left of a path (m) so that no wheel leaves the road, and its first and second derivative
    along the track. All per station, `step` m apart round the lap: `place` of the path and the `left` and `right` edge, m
    from the centreline (`right` as a positive number), and whether there is a `kerb` for a wheel to run on. `kept`: (left, right)
    m to keep from each edge, for a driver who knows what lies there (sim/limit_plan.edges), instead of `kerb`."""
    spread = int(np.ceil(BLEND_M / step))
    around = np.arange(-spread, spread + 1)
    weights = 1 + np.cos(np.pi * around / (spread + 1))
    weights /= weights.sum()
    shift = np.zeros(len(place))
    for i, (side, room) in enumerate(((-1, left - place), (1, right + place))):
        short = (np.where(kerb, 0.0, np.maximum(EDGE_ROOM_M - room, 0.0)) if kept is None else
                 np.maximum(kept[i] - room, 0.0))
        short = np.max([np.roll(short, k) for k in around], axis=0)  # all of it is done where the edge comes near
        shift += side * np.sum([w * np.roll(short, k) for w, k in zip(weights, around)], axis=0)
    slope = (np.roll(shift, -1) - np.roll(shift, 1)) / (2 * step)
    return np.array([shift, slope, (np.roll(shift, -1) - 2 * shift + np.roll(shift, 1)) / step**2])


class Held:
    """Holds targets between two bounds without a jump: a target that is suddenly beyond one is brought back over some time.

    A path change starts where the car is; where the road narrows or bends meanwhile, cutting the target off at the edge moved
    it 1.3 m in 0.2 s, and the car spun after it (Imola, s 1150)."""

    def __init__(self, n_cars: int):
        self._moved = np.zeros(n_cars)

    def forget(self, cars: np.ndarray) -> None:
        """`cars` (bool) are moved by something else, as in the pit lane."""
        self._moved = np.where(cars, 0.0, self._moved)

    def step(self, target, low, high, dt: float) -> np.ndarray:
        """(m to add to `target`, m/s)."""
        change = np.clip(np.clip(target, low, high) - target - self._moved, -BACK_MPS * dt, BACK_MPS * dt)
        self._moved = self._moved + change
        return np.array([self._moved, change / dt])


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

    @staticmethod
    def way(away: float, drift: float, grip: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(m beside the path, m/s^2 to the side, s) all along the way that `start` would begin."""
        lasts = np.clip(np.sqrt(PEAK * abs(away) / (SIDE_SHARE * grip)), LEAST_S, MOST_S)
        times = np.linspace(0.0, lasts, 9)
        place, _, push = change_path(away, drift, lasts, times)
        return place, push, times

    def step(self, dt: float) -> np.ndarray:
        """Where the cars should be now beside their path, as `change_path`; zeros for a car that is there."""
        now = np.where(self._t < self.lasts, change_path(self._away, self._drift, self.lasts, self._t), 0.0)
        self._t = self._t + dt
        return now
