"""How each car does against the best and the last time, a few seconds at a time.

A lap is cut into short sections of about the same length. At the end of each one a car learns what share of its time
there it lost to the best and to the last one, so it can tell which corner was better without waiting for the line.
Times are kept in rows: one for each car in a race, or one for each circuit when all cars are driven by one learner.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SECTION_M = 200.0     # about 3 s; long enough to hold the braking and the exit of one corner [E]
MOST = 1.5            # share of time beyond which a difference says nothing, as after a spin [E]
FORGET = 0.01         # share of the way that the best time moves towards a slower one: tyres and fuel change [E]


class Sections:
    def __init__(self, n_cars: int, lengths: Sequence[float], rows: int):
        """`lengths`: metres of each circuit. `rows`: how many tables of times to keep."""
        self._length = np.asarray(lengths, dtype=float)
        self._count = np.maximum(np.round(self._length / SECTION_M).astype(int), 3)
        shape = (rows, self._count.max())
        self.best, self.last = np.full(shape, np.nan), np.full(shape, np.nan)  # s
        self.to_best, self.to_last = np.zeros(n_cars), np.zeros(n_cars)  # share of time lost in the latest section
        self._in = np.full(n_cars, -1)
        self._since = np.full(n_cars, np.nan)  # nan: joined part-way, so this section cannot be timed

    def restart(self, cars) -> None:
        """These cars were put somewhere else."""
        self._in[cars], self._since[cars] = -1, np.nan
        self.to_best[cars] = self.to_last[cars] = 0.0

    def update(self, t: np.ndarray, s: np.ndarray, v: np.ndarray, track: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Once per step, with each car's clock, place and speed. Returns which cars finished a section they were timed in."""
        count = self._count[track]
        place = np.asarray(s) / self._length[track] * count
        now = place.astype(int) % count
        entered = (now != self._in) & (self._in >= 0)
        follows = entered & (now == (self._in + 1) % count)
        moment = t - (place - np.floor(place)) * self._length[track] / count / np.maximum(v, 1.0)
        timed = follows & np.isfinite(self._since)
        self._compare(np.flatnonzero(timed), self._in, moment - self._since, row)
        self._since = np.where(follows, moment, np.where(now != self._in, np.nan, self._since))
        self._in = now
        return timed

    def _compare(self, cars: np.ndarray, section: np.ndarray, took: np.ndarray, row: np.ndarray) -> None:
        if not len(cars):
            return
        at, took = (row[cars], section[cars]), took[cars]
        best, last = self.best[at], self.last[at]
        for kept, reference in ((self.to_best, best), (self.to_last, last)):
            share = np.where(np.isfinite(reference), took / reference - 1, 0.0)
            kept[cars] = np.clip(share, -MOST, MOST)
        self.best[at] = np.where(np.isfinite(best), np.where(took < best, took, best + FORGET * (took - best)), took)
        self.last[at] = took
