"""Gaps between cars in seconds, as a timing board has them: how much later a car passes the place that another one passed.

Metres divided by the car's own speed (race/order.py) jump in every braking zone, because both cars are then slow at
different moments. Here the road has a timing mark every MARK_M, and the time of every car at every mark is kept.
"""
from __future__ import annotations

import numpy as np

MARK_M = 50.0
OVER_M = 1000.0    # road over which the change of a gap is told


class TimeGaps:
    def __init__(self, distance: np.ndarray, laps_m: float):
        """`distance`: race distance of each car now. `laps_m`: length of the race."""
        self._first = int(np.floor(np.min(distance) / MARK_M))
        marks = int(np.ceil(laps_m / MARK_M)) - self._first + 2
        self._times = np.full((len(distance), marks), np.nan)
        self._distance, self._t = np.array(distance, dtype=float), 0.0
        self._last = np.floor(self._distance / MARK_M).astype(int) - self._first  # latest mark that each car passed

    def update(self, distance: np.ndarray, t: float) -> None:
        """After every step. A car that is put back a little keeps the marks that it has passed."""
        reached = np.minimum(np.floor(distance / MARK_M).astype(int) - self._first, self._times.shape[1] - 1)
        for c in np.flatnonzero(reached > self._last):
            marks = np.arange(self._last[c] + 1, reached[c] + 1)
            share = ((marks + self._first) * MARK_M - self._distance[c]) / (distance[c] - self._distance[c])
            self._times[c, marks] = self._t + np.clip(share, 0.0, 1.0) * (t - self._t)
            self._last[c] = reached[c]
        self._distance, self._t = np.array(distance, dtype=float), t

    def between(self, c: int, ahead: int) -> float:
        """Seconds from `ahead` to `c` at the last mark of `c`; NaN while unknown, or if `c` was there first."""
        gap = self._at(c, ahead, self._last[c])
        return gap if gap >= 0 else np.nan

    def change(self, c: int, ahead: int) -> float:
        """Seconds that the gap grew over the last kilometre: negative for a car that catches up."""
        return self._at(c, ahead, self._last[c]) - self._at(c, ahead, self._last[c] - round(OVER_M / MARK_M))

    def _at(self, c: int, ahead: int, mark: int) -> float:
        return float(self._times[c, mark] - self._times[ahead, mark]) if mark >= 0 else np.nan
