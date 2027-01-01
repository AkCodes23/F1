"""A rival that attacks, for training races: the rule driver of rules.py, which leaves the racing line to pass the car ahead.

On a straight close behind another car it moves to the half of the road that is inside of the next corner, brakes there and goes
round on the line of that half, so beside each other there is room for both. It returns to the racing line on the next straight.
It takes chances that race drivers of this project mostly leave alone (race/overtaking.py): a learner has to meet attacks to
learn to defend and to leave room. Simple and quick, because it drives in every step of the training. All numbers are
estimates [E].
"""
from __future__ import annotations

import numpy as np

from f1sim.race.awareness import STEP_M
from f1sim.race.easing import Easing
from f1sim.race.paths import LEFT, LINE, RIGHT
from f1sim.sim.dynamics import COND

SHARE = 0.5                 # of the rivals of the rules
PACE = (0.90, 0.97)         # share of the grip, drawn for every run
BEHIND_S = 0.8              # s behind another car from which it looks for a way past
SETTLED_S = 1.2             # s before the braking point by which it has to have begun
PAST_M, LOST_M = 8.0, 40.0  # ahead of the other car, and behind it, where the attack is over
BESIDE_M = 7.0              # m along the road within which nobody changes path
TURN_M = 120.0              # after the braking point, in which the way of the corner is read
STRAIGHT, STRAIGHT_S = 0.004, 1.2   # 1/m: it changes its path only if the road bends less for this long
AIR_GRIP = 0.35             # of its downforce share lost, how much less grip it counts on


class Attacker:
    """Drives the cars `cars` of a field for a RuleDriver whose `expert` has the three paths of `paths`."""

    def __init__(self, field, expert, paths, cars: np.ndarray):
        track, n = field.sim.tracks[0], len(cars)
        self._field, self._expert, self._paths, self._cars = field, expert, paths, cars
        self.on = np.zeros(n, dtype=bool)          # which of them attack in their present run
        self._target, self._easing = np.full(n, -1), Easing(n)
        corners = field.aware.corners
        near = lambda metres: np.searchsorted(track.s, metres % track.length, side="right") - 1
        bend = [track.curvature[near(start + np.arange(0.0, TURN_M, STEP_M))] for start in corners.start]
        self._inside = np.array([LEFT if b[np.abs(b).argmax()] > 0 else RIGHT for b in bend])
        self._bends = np.abs(np.interp(np.arange(len(corners.coming)) * STEP_M, track.s, track.curvature))

    def begin(self, k: int, on: bool) -> None:
        """Car cars[k] starts a run."""
        self.on[k], self._target[k], self._expert.path[k] = on, -1, LINE
        self._easing.start(np.arange(len(self.on)) == k, *np.zeros((2, len(self.on))), np.full(len(self.on), 10.0))

    def keep(self, k: int, side: int) -> None:
        """Car cars[k], which does not attack, drives this run on the left (1) or the right (-1) half of the road, from where that path is."""
        c, sim = self._cars[k], self._field.sim
        path = self._expert.path[k] = LEFT if side > 0 else RIGHT
        beside = float(self._paths.lateral(path, sim.s[c:c + 1])[0])
        sim.place(c, sim.s[c], beside, sim.v[c])

    def plan(self) -> None:
        """Once per step: the path of every attacker, and how it gets there."""
        field, sim, expert = self._field, self._field.sim, self._expert
        before = expert.path.copy()
        for k in np.flatnonzero(self.on):
            c = self._cars[k]
            mates = self._mates(c)
            gaps = self._gap(c, mates)
            o = self._target[k]
            if o >= 0 and not (field.present[o] and -PAST_M < self._gap(c, o) < LOST_M):
                self._target[k] = o = -1
            if not self._straight(c) or (np.abs(gaps) < BESIDE_M).any():
                continue
            if o < 0:
                self._target[k] = o = self._choose(c, mates, gaps)
            if o < 0:
                expert.path[k] = LINE
            elif expert.path[k] == LINE:
                expert.path[k] = self._inside[field.aware.corners.coming[field.aware.corners.at(sim.s[c:c + 1])[0]]]
        moved = expert.path != before
        if moved.any():
            v = np.maximum(sim.v[self._cars], 1.0)
            self._easing.start(moved, *expert.beside_path(), expert.trust * sim.car.grip(v))
        expert.aside, expert.throttle = self._easing.step(sim.dt), self._easing.throttle

    def grip(self) -> np.ndarray:
        """Share of the grip that is left in the air behind another car."""
        return 1 - AIR_GRIP * self.on * (1 - self._field.sim.cond[self._cars, COND["lift_front"]])

    def going_to(self, s: np.ndarray) -> np.ndarray:
        """m left of the centreline of each car's path at the places `s`, (cars, places)."""
        return np.stack([self._paths.lateral(path, row) for path, row in zip(self._expert.path, s)])

    def _mates(self, c: int) -> np.ndarray:
        first = c - c % self._field.racers
        mates = np.arange(first, first + self._field.racers)
        return mates[(mates != c) & self._field.present[mates]] if self._field.present[c] else mates[:0]

    def _gap(self, c: int, o) -> np.ndarray:
        """m along the road from c to o."""
        length = self._field._length[c]
        return (self._field.sim.s[o] - self._field.sim.s[c] + length / 2) % length - length / 2

    def _straight(self, c: int) -> bool:
        first = int(self._field.sim.s[c] / STEP_M)
        ahead = np.arange(first, first + int(STRAIGHT_S * max(self._field.sim.v[c], 0.0) / STEP_M) + 1)
        return bool(self._bends[ahead % len(self._bends)].max() < STRAIGHT)

    def _choose(self, c: int, mates: np.ndarray, gaps: np.ndarray) -> int:
        """The car just ahead, if there is time to get out of its slipstream before the next corner; else -1."""
        sim, corners = self._field.sim, self._field.aware.corners
        near = (gaps > 0) & (gaps < BEHIND_S * max(sim.v[c], 20.0))
        if not near.any() or corners.to_brake[corners.at(sim.s[c:c + 1])[0]] < SETTLED_S * sim.v[c]:
            return -1
        return int(mates[near][gaps[near].argmin()])
