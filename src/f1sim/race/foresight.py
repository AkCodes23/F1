"""What a driver remembers of a corner that cost the tyres grip: the next lap he brakes for the grip that there will be, not for that of now.

A driver judges the tyres by what they give now. On the straight before a long corner that is too much: the front tyres slide, heat up
and give less from one second to the next, up to a tenth in the first right-hander of Lusail. The car then arrives as fast as fresh
tyres allow, runs wide, slides more for it, and does the same again a lap later. The lap is cut at the braking points, as in lessons.py.
"""
from __future__ import annotations

import numpy as np

SEEN_BEFORE_S = 2.0        # s before a braking point from which the corner behind it counts [E]
USUAL = 0.04               # share of the grip that a corner may cost without anybody noticing [E]
MOST_LOST = 0.20           # what is lost beyond this has another reason: a damaged car, a puncture, rain [E]
FORGETS = 0.33             # share of a corner's loss forgotten after a lap on which it cost less [E]


class Foresight:
    def __init__(self, n_cars: int, starts: np.ndarray, length: float):
        """`starts`: metres of the braking points, rising."""
        self._starts, self._length, self._cars = np.asarray(starts, dtype=float), length, np.arange(n_cars)
        self.lost = np.zeros((n_cars, len(self._starts)))     # share of the grip that each part of the lap cost
        self._where = np.zeros_like(self.lost)                # m after the braking point where the least was left
        self._part = np.full(n_cars, -1)
        self._from, self._least, self._least_at = np.ones(n_cars), np.ones(n_cars), np.zeros(n_cars)

    def update(self, s: np.ndarray, felt: np.ndarray, fresh: np.ndarray) -> None:
        """Once per step. `felt`: share of the usual grip each driver feels. `fresh`: cars on their way to other tyres, or without any story."""
        part = (np.searchsorted(self._starts, np.asarray(s) % self._length, side="right") - 1) % len(self._starts)
        for c in np.flatnonzero(part != self._part):
            k = self._part[c]
            if k >= 0 and part[c] == (k + 1) % len(self._starts):
                lost = 1.0 - self._least[c] / self._from[c]
                if lost <= MOST_LOST:
                    self.lost[c, k] = max(lost, self.lost[c, k] + FORGETS * (lost - self.lost[c, k]))
                    self._where[c, k] = self._least_at[c]
            self._part[c], self._from[c], self._least[c], self._least_at[c] = part[c], felt[c], felt[c], 0.0
        less = felt < self._least
        self._least = np.where(less, felt, self._least)
        self._least_at = np.where(less, (s - self._starts[self._part]) % self._length, self._least_at)
        self.lost[fresh] = 0.0
        self._from, self._least = np.where(fresh, felt, self._from), np.where(fresh, felt, self._least)

    def share(self, s: np.ndarray, v: np.ndarray, felt: np.ndarray) -> np.ndarray:
        """Share of the grip felt now that there will be in the corner that each car is in or comes to."""
        here, then = self._part, (self._part + 1) % len(self._starts)
        kept = 1.0 - np.maximum(self.lost - USUAL, 0.0)
        inside = (s - self._starts[here]) % self._length < self._where[self._cars, here]
        now = np.where(inside, np.minimum(kept[self._cars, here] * self._from / felt, 1.0), 1.0)
        near = (self._starts[then] - s) % self._length < SEEN_BEFORE_S * v
        return np.minimum(now, np.where(near, kept[self._cars, then], 1.0))
