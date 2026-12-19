"""A driver built by hand: follows the racing line at the speed the car's limits allow. It never learns.

How it drives:
  * the plan (racing line, speed and acceleration along it) comes from the car's own limits with a margin,
    so braking points, trail braking into the corner and the throttle on the way out are all in the plan;
  * the wheel takes the line's bend a moment ahead and corrects for being beside it or pointing wrong;
  * the pedals take the planned acceleration and correct for being too fast or slow, but never ask for grip
    that cornering is using; a slide makes it ease off both.
Gears are automatic, as in the simulator.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from f1sim.car.params import CARS, HillsAlong, speed_profile
from f1sim.track.line import EDGE_MARGIN_M, racing_line
from f1sim.track.road import load_road

from .batch import BatchSim
from .dynamics import FORCE

MARGIN = 0.98             # share of the grip that the plan uses
LINE_MARGINS_M = (1.0, 1.5, 2.0, 2.5)  # car centre to white line; the first that leaves LEAST_ROOM_M is used
LEAST_ROOM_M = 0.5        # checked the way the simulator decides who is off, which is stricter inside hairpins
PREVIEW_S = 0.10          # the wheel and the tyres need this long to answer
PEDAL_PREVIEW_S = 0.05
LOOK_BASE_M, LOOK_PER_SPEED = 6.0, 0.25   # distance over which an error beside the line is taken out
FARTHEST_M = 2.0          # farther from the line than this, it returns no more sharply
SPEED_GAIN = 1.5          # m/s^2 per m/s of speed error
MAX_SLIP = 0.1            # rad of extra steering for tyre slip
GRIPPING, SLIDING = 0.10, 0.20   # rad of rear slip: up to the first the tyre still gains, at the second power is off
BRAKE_KEPT = 0.25         # share of the brakes still used at the cornering limit; being too fast is worse than wide


class Plan:
    """The line of one circuit, with planned speed and acceleration, as arrays over distance on the line."""

    def __init__(self, name: str, car, margin: float, line=None):
        road = load_road(name, car)
        self.line = line = line or _safe_line(name, car.dynamic)
        hills, flap = _along(road, line, car)
        self.speed, self.accel, _ = speed_profile(line, _Careful(car, margin), flap, hills)
        ideal = _line(name, car.dynamic, EDGE_MARGIN_M)
        self.ideal_s = speed_profile(ideal, car, *reversed(_along(road, ideal, car)))[2]
        self.slope = hills.slope if hills else np.zeros(len(line.s))
        ahead = np.roll(line.points, -1, axis=0) - np.roll(line.points, 1, axis=0)
        self.heading = np.arctan2(ahead[:, 1], ahead[:, 0])


def _along(road, line, car):
    """Hills and DRS zones at the points of a line; the simple car has neither."""
    if not car.dynamic:
        return None, None
    return HillsAlong(road, line), road.drs[np.searchsorted(road.track.s, line.station_s, side="right") - 1]


class _Careful:
    """The same car with less grip to plan with; its engine and drag are unchanged."""

    def __init__(self, car, margin: float):
        self._car, self._margin = car, margin

    def grip(self, v):
        return self._margin * self._car.grip(v)

    def grip_on_hill(self, *where):
        return self._margin * self._car.grip_on_hill(*where)

    def speeding_up(self, v, free, *flap):
        return self._car.speeding_up(v, self._margin * free, *flap)

    def slowing_down(self, v, free):
        return self._car.slowing_down(v, self._margin * free)


@lru_cache(maxsize=None)
def _line(name: str, dynamic: bool, margin: float):
    return racing_line(load_road(name, CARS["f1-2025" if dynamic else "f1"]).track, margin)


@lru_cache(maxsize=None)
def _safe_line(name: str, dynamic: bool):
    track = load_road(name, CARS["f1-2025" if dynamic else "f1"]).track
    for margin in LINE_MARGINS_M:
        line = _line(name, dynamic, margin)
        if _least_room(track, line) >= LEAST_ROOM_M:
            break
    return line


def _least_room(track, line) -> float:
    """Smallest distance to a track edge along the line, looked at every half metre."""
    closed = np.vstack([line.points, line.points[:1]])
    least, hint = np.inf, None
    for at in np.arange(0, len(line.points), 0.5 * len(line.points) / line.length):
        i = int(at)
        x, y = closed[i] + (at - i) * (closed[i + 1] - closed[i])
        found = track.project(x, y, hint)
        hint = found.s
        right, left = track.widths_at(found.s)
        least = min(least, found.lateral + right, left - found.lateral)
    return least


@lru_cache(maxsize=128)
def plan_for(name: str, car, margin: float = MARGIN) -> Plan:
    return Plan(name, car, margin)


class ExpertDriver:
    """Drives every car of a BatchSim. `offset` is how far each is from the line (m, + = left of it).

    For races, `levels` gives several paths and grip levels instead: levels[level][path] is a Plan. The caller
    then sets per car `path`, `level` (may lie between two) and `most_accel` (m/s^2, negative makes it brake).
    """

    def __init__(self, sim: BatchSim, margin: float = MARGIN, levels: list[list[Plan]] | None = None):
        levels = levels or [[plan_for(name, sim.car, margin) for name in sim.names]]
        self.sim, self.plans = sim, levels[0]
        self.path = sim.track_id if len(levels) == 1 else np.zeros(sim.n_cars, dtype=np.int64)
        size = max(len(p.line.s) for p in self.plans)
        pad = lambda get, plans=self.plans: np.stack([np.resize(get(p), size) for p in plans])
        self._n = np.array([len(p.line.s) for p in self.plans])
        self._gap = np.array([p.line.length for p in self.plans]) / self._n
        self._x, self._y = pad(lambda p: p.line.points[:, 0]), pad(lambda p: p.line.points[:, 1])
        self._bend, self._heading = pad(lambda p: p.line.curvature), pad(lambda p: p.heading)
        self._speeds = [pad(lambda p: p.speed, plans) for plans in levels]
        self._accels = [pad(lambda p: p.accel, plans) for plans in levels]
        self._slope = pad(lambda p: p.slope)
        self.offset, self.level = np.zeros(sim.n_cars), np.zeros(sim.n_cars)
        self.most_accel = np.full(sim.n_cars, np.inf)
        self.trust = np.ones(sim.n_cars)  # share of the dry grip to steer, brake and accelerate with

    @property
    def ideal_laps(self) -> np.ndarray:
        """Seconds of the perfect lap for each car's circuit, at the full grip."""
        return np.array([p.ideal_s for p in self.plans])[self.path]

    def _locate(self) -> np.ndarray:
        """Place on the line, as a fractional index. Searches near where the car is along the road."""
        sim, k = self.sim, self.path
        guess = np.array([np.searchsorted(self.plans[t].line.station_s, s) for t, s in zip(k, sim.s)])
        near = (guess[:, None] + np.arange(-12, 13)) % self._n[k][:, None]
        row = k[:, None]
        best = np.argmin((self._x[row, near] - sim.x[:, None]) ** 2 + (self._y[row, near] - sim.y[:, None]) ** 2, axis=1)
        i = near[np.arange(sim.n_cars), best]
        dx, dy, h = sim.x - self._x[k, i], sim.y - self._y[k, i], self._heading[k, i]
        self.offset = -dx * np.sin(h) + dy * np.cos(h)
        return i + (dx * np.cos(h) + dy * np.sin(h)) / self._gap[k]

    def _at(self, table: np.ndarray, place: np.ndarray) -> np.ndarray:
        k = self.path
        low = np.floor(place).astype(int)
        share, n = place - low, self._n[k]
        return (1 - share) * table[k, low % n] + share * table[k, (low + 1) % n]

    def _planned(self, tables: list[np.ndarray], place: np.ndarray) -> np.ndarray:
        """Value of the plan for each car's grip level."""
        out = self._at(tables[0], place)
        for i in range(1, len(tables)):
            share = np.clip(self.level - (i - 1), 0.0, 1.0)
            out = out + share * (self._at(tables[i], place) - self._at(tables[i - 1], place))
        return out

    def act(self) -> np.ndarray:
        sim, k = self.sim, self.path
        v, place = np.maximum(sim.v, 1.0), self._locate()
        bend = self._wanted_bend(v, place)
        steer = self._steer(v, bend)
        ahead = place + PEDAL_PREVIEW_S * v / self._gap[k]
        planned, accel = self._planned(self._speeds, ahead), self._planned(self._accels, ahead)
        want = np.minimum(accel + SPEED_GAIN * (planned - v), self.most_accel)
        pedal = self._pedal(v, want, self._at(self._slope, place), 
                            v**2 * np.maximum(np.abs(self._at(self._bend, place)), np.abs(bend)))
        return np.clip(np.column_stack([steer / sim.steer_limit(), pedal]), -1, 1)

    def _wanted_bend(self, v, place) -> np.ndarray:
        """Curvature to drive: the line's, plus what brings the car back to it, within what the tyres can do."""
        sim, k = self.sim, self.path
        near = np.floor(place).astype(int) % self._n[k]
        moving = sim.heading + (np.arctan2(sim.vy, v) if sim.car.dynamic else 0.0)
        wrong = (moving - self._heading[k, near] - (place - np.floor(place)) * self._gap[k] * self._bend[k, near]
                 + np.pi) % (2 * np.pi) - np.pi
        reach = LOOK_BASE_M + LOOK_PER_SPEED * v
        line = self._at(self._bend, place + PREVIEW_S * v / self._gap[k])
        bend = line - 2 * np.sin(wrong) / reach - 2 * np.clip(self.offset, -FARTHEST_M, FARTHEST_M) / reach**2
        limit = np.maximum(self.trust * sim.car.grip(v) / v**2, 1.05 * np.abs(line))  # banked corners allow more than a flat road
        return np.clip(bend, -limit, limit)

    def _steer(self, v, bend) -> np.ndarray:
        sim = self.sim
        steer = np.arctan(sim.car.wheelbase * bend)
        if sim.car.dynamic:  # its tyres need slip to turn the car
            slip = sim.force[:, FORCE["slip_rear"]] - sim.force[:, FORCE["slip_front"]]
            steer = steer + np.clip(slip, -MAX_SLIP, MAX_SLIP)
        return steer

    def _pedal(self, v, want, slope, sideways) -> np.ndarray:
        """Pedal for an acceleration (m/s^2, as felt on a level road plus the pull of the hill)."""
        sim, car = self.sim, self.sim.car
        want = want + 9.81 * np.sin(slope)
        if not car.dynamic:
            free = np.sqrt(np.maximum(1 - sim.load**2, 0.0))
            push = want + car.drag * v**2 + car.rolling
            drive = np.minimum(car.power_per_mass / v, car.traction * car.grip(v) * free)
            stop = car.grip(v) * np.maximum(free, 0.05)
            return np.where(push >= 0, push / np.maximum(drive, 0.1), push / stop)
        spare = np.sqrt(1 - np.minimum(sideways / (self.trust * car.grip(v)), 1.0) ** 2)
        slip = np.abs(sim.force[:, FORCE["slip_rear"]])
        held = np.clip((SLIDING - slip) / (SLIDING - GRIPPING), 0.0, 1.0)
        force = (want + car.drag_force(v) / car.mass) * car.mass * car.rotating
        push = np.minimum(force * v / car.power, car.traction_pedal(v, spare * self.trust) * held)
        most = self.trust * car._at("stop", v) * np.maximum(spare, BRAKE_KEPT) * car.mass * car.rotating
        return np.where(force >= 0, push, np.maximum(force, -most) / car.brake_force)
