"""The rules as a driver in training races: the Apprentice's teacher, and a rival for every learner.

Simpler and faster than race/drivers.py: the racing line of least lap time, at a grip that worn tyres still give, and never
into the car ahead. It does not attack or defend.
"""
from __future__ import annotations

import numpy as np

from f1sim.race.cockpit import AHEAD_M
from f1sim.race.paths import WET_LEVELS
from f1sim.sim.expert import ExpertDriver, plan_for
from f1sim.sim.practice import World

TAUGHT_PACE = 0.95          # share of the grip that the teacher uses
SURE_STOP = -8.0            # m/s^2: it brakes at once when a car ahead needs more than this
KEPT = 0.97                 # times the speed allowed under flags
GENTLE_STOP, HARDEST = 6.0, 20.0   # m/s^2 for them
IN_WAY_M = 2.5              # sideways
ROOM_M, ROOM_S = 2.0, 0.35  # nose to tail, and the time on top of it: a queue closes up before a hairpin


class _QuickExpert(ExpertDriver):
    """The same driver, reading only the two plans around each car's grip level instead of all of them: in training the
    rules drive in every step. It rounds differently in the last digit."""

    def __init__(self, sim, levels):
        super().__init__(sim, levels=levels)
        self._stacked = {id(tables): np.stack(tables) for tables in (self._speeds, self._accels)}

    def _planned(self, tables: list[np.ndarray], place: np.ndarray) -> np.ndarray:
        stacked, k = self._stacked[id(tables)], self.path
        level = np.clip(self.level, 0.0, len(tables) - 1)
        under = np.minimum(level.astype(int), len(tables) - 2)
        low = np.floor(place).astype(int)
        share, n = place - low, self._n[k]
        here, then = low % n, (low + 1) % n
        at = lambda row: (1 - share) * stacked[row, k, here] + share * stacked[row, k, then]
        return at(under) + (level - under) * (at(under + 1) - at(under))


class RuleDriver:
    def __init__(self, field):
        """`field`: a RacingEpisodes (racing.py)."""
        levels = [[plan_for(field.sim.names[0], field.sim.car, grip, True, World.of(field.sim))] for grip in WET_LEVELS]
        self._field, self._expert = field, _QuickExpert(field.sim, levels)
        self._expert.releases_brakes = True
        self.pace = np.full(field.sim.n_cars, TAUGHT_PACE)
        self._shown = None

    def show(self) -> np.ndarray:
        """As a call, for lessons: the next call, in the same step, gives the same answer without working it out again."""
        self._shown = self.drive()
        return self._shown

    def __call__(self) -> np.ndarray:
        """What the rules would do now, for every car of the field."""
        shown, self._shown = self._shown, None
        return self.drive() if shown is None else shown

    def drive(self) -> np.ndarray:
        out, expert = self._field.sim.condition.outputs, self._expert
        grip = self.pace * np.minimum(np.minimum(out.grip_front, out.grip_rear), 1.0)
        if self._field.days is not None:  # water counts; a few marbles do not
            grip = grip * self._field.sky.grip_at_speed(self._field.sim, 0.0)
        expert.trust[:] = grip
        expert.level = np.interp(-grip * WET_LEVELS[0], -np.array(WET_LEVELS), np.arange(len(WET_LEVELS)))
        expert.most_accel = np.minimum(self._following(), self._allowed())
        return expert.act()

    def _allowed(self) -> np.ndarray:
        """m/s^2 that keep to the speed limits of flags, if the field has any."""
        flags, v = self._field.flags, self._field.sim.v
        if flags is None:
            return np.full(len(v), np.inf)
        soon = np.sqrt((KEPT * flags.ahead)**2 + 2 * GENTLE_STOP * AHEAD_M)
        return np.maximum(1.5 * (np.minimum(KEPT * flags.limit, soon) - v), -HARDEST)

    def _following(self) -> np.ndarray:
        """m/s^2 at most behind a car in the way."""
        field, sim = self._field, self._field.sim
        gaps, shape = field._gaps(), (-1, field.racers)
        lateral, v = sim.lateral.reshape(shape), sim.v.reshape(shape)
        on_line = (np.abs(sim.lateral - field._line[sim.near]) < IN_WAY_M).reshape(shape)  # where this car is going
        in_way = (gaps > 0) & field.present.reshape(shape)[:, :, None] & ((np.abs(lateral[:, None, :] - lateral[:, :, None]) < IN_WAY_M) | on_line[:, None, :])
        room = gaps - sim.car.length - ROOM_M - ROOM_S * v[:, :, None]
        closing = v[:, :, None] - v[:, None, :]
        stop = np.where(closing > 0, -closing**2 / (2 * np.maximum(room, 0.5)), np.inf)
        kept = np.minimum(1.5 * room - 2.5 * closing, np.where(stop < SURE_STOP, stop, np.inf))
        return np.where(in_way, kept, np.inf).min(axis=2).ravel()
