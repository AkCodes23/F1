"""Trained models as race drivers, one per car, with the rule-based driver as a helper.

The models learned alone on a dry road with fresh tyres. They see neither other cars nor their own tyres, and nobody
taught them the pit lane. So a model drives its car whenever it is alone, and the rules take the wheel near other cars,
on the way into and out of the pits, when race control slows the field, on a slippery road, and when the car has left
the road or spins. In traffic and afterwards the wheel changes hands on a straight only: in mid-corner or while braking, a driver
who takes over from another one spins. `helped` says who drives now and `share_helped` how much of the race the rules drove: a result with
much help says little about the model.

A model cannot feel lost grip, but it can see its speed. With less grip it is shown a higher one, as if it were as
close to the limit as a car with new tyres at that speed, so it brakes earlier.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .control import ObedientDrivers, RaceControl
from .race import Race

Policy = Callable[[np.ndarray], np.ndarray]

SURE_GRIP = 0.88            # share of the judged grip that a model is told; found by trying 0.88 to 1 [E]
LEAST_GRIP = 0.62           # below this share of the usual grip, as in rain, the model knows nothing useful [E]
TRAFFIC_M, TRAFFIC_S = 12.0, 0.5   # metres to a car ahead, plus this many seconds, where help starts [E]
BESIDE_M = 11.0             # m along the road: beside or just behind
URGENT_S = 1.0              # with less time than this to a car ahead at the present closing speed, help comes at once [E]
OUT_BY_M = 3.0              # help this far over the white line; models use a metre of it on purpose [E]
ASTRAY = 0.35               # rad between where the car points and where it goes: it is spinning [E]
HELP_S = 1.5                # help lasts at least this long, so that the two do not take turns every moment [E]
CLEAR_S = 2.0               # the wheel changes hands only if the road is straight for this long [E]
PIT_WITHIN_M = 500.0        # m before the pit entry where a car that was called in gets help


class ModelDrivers(ObedientDrivers):
    """`policies`: for each car a function from what it sees to its actions, or None for the rules alone."""

    def __init__(self, race: Race, control: RaceControl, policies: Sequence[Policy | None], **options):
        if len(policies) != race.sim.n_cars:
            raise ValueError("every car needs a model or None")
        super().__init__(race, control, **options)
        self.policies = tuple(policies)
        self._has_model = np.array([p is not None for p in policies])
        self.helped = np.zeros(race.sim.n_cars, dtype=bool)
        self._help_left = np.zeros(race.sim.n_cars)
        self._driven, self._assisted = np.zeros(race.sim.n_cars), np.zeros(race.sim.n_cars)

    def act(self) -> np.ndarray:
        actions = super().act()
        race, sim = self.race, self.race.sim
        driving = self._has_model & race.running
        self.helped = driving & self._who_drives()
        self._driven += driving
        self._assisted += self.helped
        alone = np.flatnonzero(driving & ~self.helped)
        if len(alone):
            seen = sim.observe(alone)
            seen[:, 0] = np.minimum(seen[:, 0] / np.sqrt(self.told_grip(self.felt[alone])), 5.0)
            for row, c in enumerate(alone):
                actions[c] = self.policies[c](seen[row: row + 1])[0]
        return actions

    def share_helped(self) -> np.ndarray:
        """Share of its time on the road that the rules drove each model's car."""
        return self._assisted / np.maximum(self._driven, 1)

    @staticmethod
    def told_grip(felt):
        return np.minimum(SURE_GRIP * np.asarray(felt), 1.0)

    def _who_drives(self) -> np.ndarray:
        """Where the rules drive from now on."""
        now, wanted = self._needs_help_now(), self._in_traffic() | self._near_pits()
        self._help_left = np.where(now | wanted, HELP_S, np.maximum(self._help_left - self.race.sim.dt, 0.0))
        calm = np.array([self._calm[c] and self._straight(c, CLEAR_S) for c in range(len(now))])
        return np.where(self.helped, (self._help_left > 0) | ~calm, now | wanted & calm)

    def _needs_help_now(self) -> np.ndarray:
        race = self.race
        return (self._going_astray() | self._closing_in() | (self.felt < LEAST_GRIP) | np.isfinite(self.control.most_accel)
                | race.trouble.must_stop | race.trouble.broken_down | (race.pits.inside if race.pits else False))

    def _ahead(self) -> np.ndarray:
        """m along the road to every other car, [me, other], negative behind."""
        s, length = self.race.sim.s, self.paths.length
        return (s[None, :] - s[:, None] + length / 2) % length - length / 2

    def _closing_in(self) -> np.ndarray:
        sim, ahead = self.race.sim, self._ahead()
        closing = sim.v[:, None] - sim.v[None, :]
        near = (ahead > 0) & (ahead - sim.car.length < URGENT_S * closing) & ~self.race.absent[None, :]
        return near.any(axis=1)

    def _in_traffic(self) -> np.ndarray:
        race, sim, ahead = self.race, self.race.sim, self._ahead()
        near = (ahead > -BESIDE_M) & (ahead < TRAFFIC_M + TRAFFIC_S * np.maximum(sim.v, 0.0)[:, None])
        near &= ~race.absent[None, :]
        np.fill_diagonal(near, False)
        return near.any(axis=1)

    def _going_astray(self) -> np.ndarray:
        sim = self.race.sim
        spinning = np.abs(np.arctan2(sim.vy, np.maximum(sim.v, 1.0))) > ASTRAY
        return (np.maximum(sim.lateral - sim.left, -sim.lateral - sim.right) > OUT_BY_M) | spinning

    def _near_pits(self) -> np.ndarray:
        pits = self.race.pits
        if pits is None:
            return np.zeros(self.race.sim.n_cars, dtype=bool)
        to_entry = np.array([pits.speed_cap(c)[0] for c in range(self.race.sim.n_cars)])
        return pits.inside | (to_entry < PIT_WITHIN_M)
