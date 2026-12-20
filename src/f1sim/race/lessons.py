"""What a rule-based driver learns from one lap to the next, from the difference to its best and its last lap.

The lap is cut at the braking points, so each part holds one corner and the straight that its exit speed leads on to.
After every part driven in clean air the driver compares the time with its best one there. Faster: that amount of grip
is the new mark, and the next lap tries a little more of the same. Slower: back to the mark, and half as much the other
way. A slide means less grip there. Fuel, tyres and the road change the whole lap at once, so what a lap loses
everywhere is taken off before a part is judged.
"""
from __future__ import annotations

import numpy as np

LEAST, MOST = -0.03, 0.025  # share of grip that a driver may take off or add in one part of the lap [E]
TRY, SMALLEST = 0.006, 0.0015   # first and smallest change from one lap to the next [E]
AFTER_SLIDE = 0.012         # taken off where the car slid [E]
NOISE = 0.0005              # share of a part's time below which two laps count as equally fast [E]


class Lessons:
    def __init__(self, n_cars: int, starts: np.ndarray, length: float):
        """`starts`: metres of the braking points, rising."""
        self._starts, self._length = np.asarray(starts, dtype=float), length
        shape = (n_cars, len(self._starts))
        self.extra = np.zeros(shape)                 # share of grip each car adds in each part
        self.best, self.last = np.full(shape, np.inf), np.full(shape, np.nan)   # s
        self._mark = np.zeros(shape)                 # `extra` of the best time
        self._level = np.zeros(shape)                # what the whole lap had lost when the best time was set
        self._change = np.full(shape, TRY)
        self._part = np.full(n_cars, -1)
        self._since = np.full(n_cars, np.nan)        # nan: joined part-way, so this part cannot be timed
        self._clean, self._slid = np.ones(n_cars, dtype=bool), np.zeros(n_cars, dtype=bool)

    def update(self, t: float, s: np.ndarray, clean: np.ndarray, slid: np.ndarray) -> None:
        """Once per step. `clean`: nothing but the driver decides the pace now. `slid`: lost the car for a moment."""
        part = (np.searchsorted(self._starts, np.asarray(s) % self._length, side="right") - 1) % len(self._starts)
        for c in np.flatnonzero(part != self._part):
            k = self._part[c]
            if k >= 0 and part[c] == (k + 1) % len(self._starts) and np.isfinite(self._since[c]):
                self._finish(c, k, t - self._since[c])
            self._since[c] = t if k >= 0 else np.nan
            self._part[c], self._clean[c], self._slid[c] = part[c], True, False
        self._clean &= clean
        self._slid |= slid

    def now(self) -> np.ndarray:
        """Share of grip to add at the place where each car is."""
        return np.where(self._part >= 0, self.extra[np.arange(len(self._part)), self._part], 0.0)

    def _finish(self, c: int, k: int, took: float) -> None:
        if self._slid[c]:
            self._mark[c, k] = max(self.extra[c, k] - AFTER_SLIDE, LEAST)
            self.extra[c, k], self._change[c, k] = self._mark[c, k], SMALLEST
            self.last[c, k] = took
            return
        if not self._clean[c]:
            return
        self.last[c, k] = took
        if not np.isfinite(self.best[c, k]):
            self._learn(c, k, took, 0.0)
            return
        level = self._whole_lap(c)
        # a part's own gain: what it lost, less what every part lost since that mark was set
        gained = self.best[c, k] * (1 + level - self._level[c, k]) - took
        if gained > NOISE * took:
            self._learn(c, k, took, level)
            return
        if self.extra[c, k] == self._mark[c, k]:  # the same grip again and no faster: try once more from here
            self._try(c, k)
            return
        half = 0.5 * self._change[c, k]
        self._change[c, k] = -np.sign(half) * max(abs(half), SMALLEST)
        self._try(c, k)

    def _learn(self, c: int, k: int, took: float, level: float) -> None:
        self.best[c, k], self._mark[c, k], self._level[c, k] = took, self.extra[c, k], level
        self._try(c, k)

    def _try(self, c: int, k: int) -> None:
        self.extra[c, k] = np.clip(self._mark[c, k] + self._change[c, k], LEAST, MOST)

    def _whole_lap(self, c: int) -> float:
        """Share of time that the lap as a whole has lost: the middle one of all parts, so one good corner stays one."""
        known = np.isfinite(self.best[c]) & np.isfinite(self.last[c])
        return float(np.median(self.last[c, known] / self.best[c, known] - 1 + self._level[c, known]))
