"""Rivals that get a corner wrong now and then, so that a learner meets chances to take and cars in trouble to keep clear of.

Before a corner a rival of the rules may make one of three mistakes, which lasts until it is through: it brakes too late and runs wide,
it is too careful, or it is late on the throttle at the exit. Only in training; exams and drills have rivals that drive as planned.
How often and how much are estimates [E], more often than real drivers, because a run lasts a minute.
"""
from __future__ import annotations

import numpy as np

OFTEN = 0.08                # of the corners
LATE, CAREFUL = (1.06, 1.18), (0.75, 0.90)   # times the grip that it counts on
LIFTED = (-4.0, 0.0)        # m/s^2 at most that it accelerates with after the slowest point
NEAR_M = 150.0              # before the braking point, where the next corner is on its mind


class Mistakes:
    def __init__(self, field, cars: np.ndarray):
        self._field, self._cars = field, cars
        self._corner, n = np.full(len(cars), -1), len(cars)
        self.grip, self.most, self.made = np.ones(n), np.full(n, np.inf), np.zeros(3, dtype=np.int64)
        self._lifts = np.full(n, np.inf)

    def begin(self, k: int) -> None:
        """Car cars[k] starts a run."""
        self._corner[k], self.grip[k], self.most[k], self._lifts[k] = -1, 1.0, np.inf, np.inf

    def step(self) -> None:
        """Once per step, before the rivals drive: `grip` times what they count on, `most` m/s^2."""
        corners, sim, rng = self._field.aware.corners, self._field.sim, self._field.rng
        s = sim.s[self._cars]
        at = corners.at(s)
        corner = np.where(corners.to_brake[at] < NEAR_M, corners.target[at], corners.within[at])
        for k in np.flatnonzero(corner != self._corner):
            self._corner[k] = corner[k]
            self.grip[k], self._lifts[k] = 1.0, np.inf
            if corner[k] < 0 or rng.random() >= OFTEN:
                continue
            what = rng.integers(3)
            self.made[what] += 1
            if what == 2:
                self._lifts[k] = rng.uniform(*LIFTED)
            else:
                self.grip[k] = rng.uniform(*(LATE, CAREFUL)[what])
        past = (s - corners.slowest[corner]) % corners.length < corners.length / 2
        self.most = np.where(past, self._lifts, np.inf)
