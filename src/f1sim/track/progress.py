"""Lap progress from accumulated signed movement along the centreline."""
from __future__ import annotations

from .model import Projection, Track

ON_LINE_M = 0.5  # a spawn this close past the line counts as being on it


class LapProgress:
    """Follows one car. Create a new instance after a reset or teleport.

    `travelled`: net metres driven along the lap since the spawn (use its change for rewards).
    `distance`:  metres past the line at the start of lap 1; negative until that first crossing.
    `laps`:      completed line-to-line laps, so the partial lap after a mid-lap spawn is not counted.

    Reversing subtracts, so oscillating over the line cannot earn laps.
    """

    def __init__(self, track: Track, x: float, y: float, spawn_s: float | None = None):
        """Pass `spawn_s` whenever it is known: at Suzuka's crossover (x, y) fits two roads."""
        self._track = track
        self.projection: Projection = track.project(x, y, hint_s=spawn_s)
        s = self.projection.s
        self._start = 0.0 if s < ON_LINE_M else s - track.length
        self.travelled = 0.0

    @property
    def distance(self) -> float:
        return self._start + self.travelled

    @property
    def laps(self) -> int:
        return max(0, int(self.distance // self._track.length))

    def update(self, x: float, y: float) -> Projection:
        new = self._track.project(x, y, hint_s=self.projection.s)
        self.travelled += self._track.wrap_delta(new.s - self.projection.s)
        self.projection = new
        return new
