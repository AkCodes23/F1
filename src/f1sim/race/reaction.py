"""Human reaction time: what a driver knows of other cars is a moment old.

    reaction = Reaction(sim); reaction.note()      # once per step, after it
    x, y, heading, v, vy = reaction.seen()         # of every car, as the others see it

People see a car coming and know where it will be, so what is late is only what changes: a car is seen where it would be now had it gone
on for REACTION_S as it did then, with the same braking. Who brakes at his usual place is seen right, who brakes early is seen late.
A driver feels his own car at once, so nothing of that changes.

[R] Elite racing drivers answer a light after about 0.33 s in the laboratory; on the road they expect much of what happens.
"""
from __future__ import annotations

import numpy as np

REACTION_S = 0.3
MOST_ACCEL, MOST_SIDEWAYS = 60.0, 8.0      # m/s^2 and m/s that are believed: a bump from a contact is not a way of driving


class Reaction:
    def __init__(self, sim, seconds: float = REACTION_S):
        self._sim, self._late = sim, max(round(seconds / sim.dt), 0)
        self._past = np.zeros((self._late + 2, 4, sim.n_cars))      # newest first: metres driven, m beside the middle, v, vy
        self._spawns = np.full(sim.n_cars, -1)

    def _now(self) -> np.ndarray:
        sim = self._sim
        return np.stack([sim.start + sim.travelled, sim.lateral, sim.v, sim.vy])

    def _placed(self) -> None:
        """A car that was put somewhere else is known as if it had come there at a steady speed."""
        new = self._sim.spawns != self._spawns
        if new.any():
            self._past[:, :, new] = self._now()[:, new]
            self._past[:, 0, new] -= np.arange(len(self._past))[:, None] * self._sim.dt * self._sim.v[new]
            self._spawns = self._sim.spawns.copy()

    def note(self) -> None:
        self._placed()
        self._past = np.roll(self._past, 1, axis=0)
        self._past[0] = self._now()

    def seen(self) -> tuple[np.ndarray, ...]:
        self._placed()
        sim, seconds = self._sim, self._late * self._sim.dt
        then, before, now = self._past[self._late], self._past[self._late + 1], self._now()
        driven, beside, v, vy = then
        accel = np.clip((v - before[2]) / sim.dt, -MOST_ACCEL, MOST_ACCEL)
        later = np.maximum(v + accel * seconds, np.minimum(v, 0.0))
        braked = np.where((accel < 0) & (v + accel * seconds < 0) & (v > 0), v**2 / (2 * np.maximum(-accel, 1e-6)), 0.5 * (v + later) * seconds)
        along = np.where(v > 1.0, (driven - before[0]) / sim.dt / np.maximum(v, 1.0), 1.0)     # m along the middle of the road for each one driven
        ahead = driven + np.clip(along, 0.5, 2.0) * braked - now[0]
        aside = beside + np.clip((beside - before[1]) / sim.dt, -MOST_SIDEWAYS, MOST_SIDEWAYS) * seconds - now[1]
        cos, sin = np.cos(sim.heading), np.sin(sim.heading)
        return sim.x + ahead * cos - aside * sin, sim.y + ahead * sin + aside * cos, sim.heading, later, vy


__all__ = ["REACTION_S", "Reaction"]
