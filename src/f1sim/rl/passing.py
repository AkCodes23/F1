"""Which places are won in training races.

A place that paid at once was worth diving for: four cars passed on the way off the road made up for the crash. So a pass
counts when it was held for a few seconds, by a car that stayed on the road, as race control sees it. A pass by a car that ran into the
other one shortly before, or while it has to hold the place, counts for neither of them, or a push out of the way could pay.
"""
from __future__ import annotations

import numpy as np

NEAR_M = 50.0       # no pass further apart than this, only a car that was put somewhere else
HELD_STEPS = 60     # 3 s: through the corner it was made in [E]


class Passes:
    def __init__(self, races: int, racers: int):
        self._left = np.zeros((races, racers, racers), dtype=np.int64)  # steps that a pass of (me, other) must still hold
        self._barged = np.zeros_like(self._left)                        # steps for which a pass of (me, other) counts for nobody

    def forget(self, cars: np.ndarray) -> None:
        """These cars end their runs: what is not settled yet counts for nobody."""
        race, place = np.divmod(np.asarray(cars), self._left.shape[1])
        for left in (self._left, self._barged):
            left[race, place, :] = left[race, :, place] = 0

    def barge(self, ran_into: np.ndarray) -> None:
        """`ran_into`: (races, me, other), contacts of this step in which `me` is to blame. Call before `settle`."""
        self._barged = np.where(ran_into, HELD_STEPS, np.maximum(self._barged - 1, 0))
        self._left[ran_into] = 0

    def update(self, before: np.ndarray, after: np.ndarray, off: np.ndarray, present: np.ndarray) -> np.ndarray:
        """Places (won - lost) settled in this step, (races, racers)."""
        due = self.settle(before, after, off, present)
        return due.sum(axis=2) - due.sum(axis=1)

    def settle(self, before: np.ndarray, after: np.ndarray, off: np.ndarray, present: np.ndarray) -> np.ndarray:
        """Who has won a place from whom in this step, (races, me, other). `before`, `after`: metres from me to the other,
        likewise. `off`, `present`: (races, racers)."""
        made = self.made(before, after, off, present)
        back = made & (np.swapaxes(self._left, 1, 2) > 0)  # takes back what was not settled
        self._left[np.swapaxes(back, 1, 2)] = 0
        self._left[off[:, :, None] | off[:, None, :]] = 0
        due = self._left == 1
        self._left = np.where(made & ~back & (self._barged == 0), HELD_STEPS, np.maximum(self._left - 1, 0))
        return due

    @staticmethod
    def made(before, after, off, present) -> np.ndarray:
        """Who gets in front of whom in this step, settled or not."""
        near = (np.abs(before) < NEAR_M) & (np.abs(after) < NEAR_M)
        fit = present & ~off
        return near & fit[:, :, None] & fit[:, None, :] & (before > 0) & (after <= 0)
