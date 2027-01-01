"""The rules as a driver in training races: the Apprentice's teacher, and a rival for every learner.

Simpler and faster than race/drivers.py: the racing line of least lap time, at a grip that worn tyres still give, and never
into the car ahead. It does not attack or defend, except as a rival that attacker.py leads past others.
"""
from __future__ import annotations

import numpy as np

from f1sim.race.drivers import LINE_AIR_STEP
from f1sim.race.paths import WET_LEVELS, paths_for
from f1sim.sim.expert import ExpertDriver, plan_for
from f1sim.sim.hands import in_this_air
from f1sim.sim.practice import World

from .attacker import Attacker

TAUGHT_PACE = 0.95          # share of the grip that the teacher uses
SURE_STOP = -8.0            # m/s^2: it brakes at once when a car ahead needs more than this
KEPT = 0.97                 # times the speed allowed under flags
HARDEST = 20.0              # m/s^2 for them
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


class _Seats:
    """Some cars of a BatchSim, for an ExpertDriver that drives only these: what it reads of each car is cut to them."""

    PER_CAR = frozenset(("x", "y", "s", "v", "vy", "heading", "steer", "load", "force", "yaw_rate", "lateral", "near",
                         "track_id", "last_pedal", "mass", "cond"))

    def __init__(self, sim, cars: np.ndarray):
        self._sim, self.cars, self.n_cars = sim, cars, len(cars)

    def __getattr__(self, name: str):
        value = getattr(self._sim, name)
        return value[self.cars] if name in self.PER_CAR else value

    def steer_limit(self) -> np.ndarray:
        return self._sim.steer_limit()[self.cars]


class RuleDriver:
    def __init__(self, field):
        """`field`: a RacingEpisodes (racing.py)."""
        car, world = in_this_air(field.sim, LINE_AIR_STEP), World.of(field.sim)      # as in races: thin air presses the car down less
        levels = [[plan_for(field.sim.names[0], car, grip, True, world)] for grip in WET_LEVELS]
        self._field, self._rivals = field, getattr(field, "_rivals", np.zeros(0, dtype=np.int64))
        self._expert = _QuickExpert(field.sim, levels)
        attacks = getattr(field, "aware", None) is not None and field.racers > 1 and len(self._rivals)
        paths = paths_for(field.sim.names[0], car, WET_LEVELS, True, world) if attacks else None
        self._few = _QuickExpert(_Seats(field.sim, self._rivals), paths.plans if attacks else levels) if len(self._rivals) else None
        self.attacker = Attacker(field, self._few, paths, self._rivals) if attacks else None
        for expert in filter(None, (self._expert, self._few)):
            expert.releases_brakes = True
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

    def forget(self) -> None:
        """An answer shown before belongs to the old places of the cars."""
        self._shown = None

    def for_rivals(self) -> np.ndarray:
        """What the call gives for the cars that the rules really drive. The learners' cars are left out, which are most of
        the work, unless they were just shown."""
        shown, self._shown = self._shown, None
        return self.drive(self._rivals) if shown is None or getattr(self._field, "mistakes", None) and self._field.attacks or self.attacker and self.attacker.on.any() else shown[self._rivals]

    def drive(self, cars: np.ndarray | None = None) -> np.ndarray:
        """`cars`: None for all of them, or the rivals."""
        expert = self._expert if cars is None else self._few
        cars = slice(None) if cars is None else cars
        out = self._field.sim.condition.outputs
        # Also what `randomise` changes: a teacher that does not know it drives the cars with less grip off the road.
        grip = self.pace * np.minimum(np.minimum(out.grip_front, out.grip_rear) * self._field._grip_scale, 1.0)
        if (trouble := getattr(self._field, "trouble", None)) is not None and self._field.broken.any():
            grip = grip * trouble.grip()
        if self._field.days is not None:  # water counts; a few marbles do not
            grip = grip * self._field.sky.grip_at_speed(self._field.sim, 0.0)
        most = np.minimum(self._following(attacks := expert is self._few and self.attacker and self.attacker.on.any()), self._allowed())[cars]
        grip = grip[cars]
        if expert is self._few and (mistakes := getattr(self._field, "mistakes", None)) and self._field.attacks:
            grip, most = grip * mistakes.grip, np.minimum(most, mistakes.most)
        if attacks:
            self.attacker.plan()
            grip = grip * self.attacker.grip()
        expert.trust[:] = grip
        expert.level = np.interp(-grip * WET_LEVELS[0], -np.array(WET_LEVELS), np.arange(len(WET_LEVELS)))
        expert.most_accel = most
        return expert.act()

    def _allowed(self) -> np.ndarray:
        """m/s^2 that keep to the speed limits of flags, if the field has any."""
        flags, v = self._field.flags, self._field.sim.v
        if flags is None:
            return np.full(len(v), np.inf)
        return np.maximum(flags.brakes_for(KEPT), -HARDEST)

    def _following(self, attacks: bool = False) -> np.ndarray:
        """m/s^2 at most behind a car in the way. `attacks`: attackers mind who is on their own path, not on the racing line."""
        field, sim = self._field, self._field.sim
        gaps, shape = field._gaps(), (-1, field.racers)
        lateral, v = sim.lateral.reshape(shape), sim.v.reshape(shape)
        on_line = (np.abs(sim.lateral - field._line[sim.near]) < IN_WAY_M).reshape(shape)[:, None, :]  # where this car is going
        apart = IN_WAY_M
        if attacks:
            on, apart = np.zeros(len(sim.v), dtype=bool), np.full(len(sim.v), IN_WAY_M)
            on[self._rivals], apart[self._rivals] = self.attacker.on, np.where(self.attacker.on, sim.car.width + 0.2, IN_WAY_M)
            on_path = np.repeat(on_line, field.racers, axis=1)
            races, places = np.divmod(self._rivals, field.racers)
            on_path[races, places] = np.where(self.attacker.on[:, None], np.abs(lateral[races] - self.attacker.going_to(sim.s.reshape(shape)[races])) < sim.car.width + 0.2, on_path[races, places])
            on_line, apart = on_path, apart.reshape(shape)[:, :, None]
        in_way = (gaps > 0) & field.present.reshape(shape)[:, :, None] & ((np.abs(lateral[:, None, :] - lateral[:, :, None]) < apart) | on_line)
        room = gaps - sim.car.length - ROOM_M - ROOM_S * v[:, :, None]
        closing = v[:, :, None] - v[:, None, :]
        stop = np.where(closing > 0, -closing**2 / (2 * np.maximum(room, 0.5)), np.inf)
        kept = np.minimum(1.5 * room - 2.5 * closing, np.where(stop < SURE_STOP, stop, np.inf))
        return np.where(in_way, kept, np.inf).min(axis=2).ravel()
