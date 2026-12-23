"""How cars follow each other in a queue: by time, not by distance.

A car that keeps a distance brakes on the straight as soon as the car in front of it slows for the bend. Every car behind does so a little
earlier, and the queue never closes. Real drivers keep a time: at each place they are as fast as the queue is there, a little faster when they
are too far behind and a little slower when they are close. So this keeps when a car last passed every place of the lap.

[E] GAIN, SLOWEST and FASTEST; the wanted gap in seconds is given by the caller.
"""
from __future__ import annotations

import numpy as np

GAIN = 0.25                   # share of the speed per second that a car is too far behind [E]
SLOWEST, FASTEST = 0.8, 1.4   # times the speed of the queue [E]


class Trail:
    def __init__(self, lap_m: float, cells: int):
        self._cell_m, self._lap = lap_m / cells, lap_m
        self.time = np.full(cells, -np.inf)

    def cell(self, s: np.ndarray) -> np.ndarray:
        return (s % self._lap / self._cell_m).astype(np.int64) % len(self.time)

    def share(self, s: np.ndarray, now: float, wanted_s: float) -> np.ndarray:
        """Times the speed of the queue, for cars at `s`."""
        return np.clip(1.0 + GAIN * (now - self.time[self.cell(s)] - wanted_s), SLOWEST, FASTEST)

    def leave(self, s: np.ndarray, v: np.ndarray, now: float, dt: float) -> None:
        """Cars at `s` note when they passed the cells since the last step."""
        for back in range(int(np.max(v, initial=0.0) * dt / self._cell_m) + 2):
            at = np.maximum(s - back * self._cell_m, s - v * dt)
            self.time[self.cell(at)] = now - (s - at) / np.maximum(v, 1.0)
