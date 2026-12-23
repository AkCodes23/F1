"""A driver built by hand: follows the racing line at the speed the car's limits allow. It never learns.

How it drives:
  * the plan (racing line, speed and acceleration along it) comes from the car's own limits with a margin,
    so braking points, trail braking into the corner and the throttle on the way out are all in the plan;
  * the wheel takes the line's bend a moment ahead and corrects for being beside it or pointing wrong;
  * the pedals take the planned acceleration and correct for being too fast or slow, but never ask for grip
    that cornering is using; a slide makes it ease off both.
Gears are automatic, as in the simulator.

The line is the one of least curvature. With `fast=True` it is the one of least lap time (track/fast_line.py), if the
driver can keep the car on the road with it; how much grip it may then plan with is tried out once and kept on disk.
Trained drivers and earlier results belong to the first, so that stays the default.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from f1sim.car.params import CARS, HillsAlong, speed_profile
from f1sim.track.fast_line import CACHE, cached_fast_line
from f1sim.track.line import EDGE_MARGIN_M, racing_line
from f1sim.track.road import least_margin, load_road

from .batch import BatchSim
from .dynamics import FORCE
from .hands import SharpHands, felt_brakes, felt_grip
from .limit_plan import is_sharp, plan_speeds, usable
from .practice import World, practised

MARGIN = 0.98             # share of the grip that the plan uses
LINE_MARGINS_M = (1.0, 1.5, 2.0, 2.5)  # car centre to white line; the first that leaves LEAST_ROOM_M is used
LEAST_ROOM_M = 0.5        # checked the way the simulator decides who is off, which is stricter inside hairpins
SHARP_MARGINS_M = (0.0, 0.35, 0.7, 1.0)   # tried in turn for the corrected car's line
SHARP_BEYOND_M = 0.5       # m that this line may lie outside the usable road [E]
PREVIEW_S = 0.10          # the wheel and the tyres need this long to answer
PEDAL_PREVIEW_S = 0.05
LOOK_BASE_M, LOOK_PER_SPEED = 6.0, 0.25   # distance over which an error beside the line is taken out
FARTHEST_M = 2.0          # farther from the line than this, it returns no more sharply
SPEED_GAIN = 1.5          # m/s^2 per m/s of speed error
MAX_SLIP = 0.1            # rad of extra steering for tyre slip
GRIPPING, SLIDING = 0.10, 0.20   # rad of rear slip: up to the first the tyre still gains, at the second power is off
OVERSTEER, SPINNING = np.radians(0.5), np.radians(4.0)  # rear slip beyond the front's: from the first the brakes ease, at the second they are off
SAFE_SLIDE = np.radians(5.0)      # rear slip from which the wheel is also turned back, ahead of the peak at 8.2 degrees [E]
CATCH = 0.5               # rad of steering taken back per step and rad of rear slip beyond that [E]
MOST_FRONT = np.radians(8.5)      # front slip to ask for at most: past its peak a tyre turns the car less, not more [E]
CLEAN_GRIPS = (MARGIN, 0.95, 0.92, 0.90)  # tried on the fast line; the highest at which nothing goes wrong is used
CLEAN_LAPS = 2            # driven to find out: one from standing, one flying
CLEAN_LIMIT_S = 400.0
CLEAN_VERSION = 1         # raise it when the physics or this driver change, so that everything is tried out again
CLEAN = CACHE.parent / "clean_grip"
BRAKE_KEPT = 0.25         # share of the brakes still used at the cornering limit; being too fast is worse than wide


class Plan:
    """The line of one circuit, with planned speed and acceleration, as arrays over distance on the line."""

    def __init__(self, name: str, car, margin: float, line=None, fast: bool = False, share=1.0):
        """`share`: of the grip that `margin` leaves, at each point of the line; for cars of limit_plan.is_sharp."""
        road = load_road(name, car)
        self.line = line = line or _safe_line(name, car.dynamic)
        self.grip = np.asarray(margin * share)   # of the car, one number or one for each point
        hills, flap = _along(road, line, car)
        if is_sharp(car):
            self.speed, self.accel, _ = plan_speeds(line, car, margin * share, flap, hills)
        else:
            self.speed, self.accel, _ = speed_profile(line, _Careful(car, margin), flap, hills)
        if is_sharp(car):   # its limit as docs/CALIBRATION.md has it: up to the white line
            ideal = cached_fast_line(road, car, least_margin(name, 0.0))
        else:
            ideal = cached_fast_line(road, car, EDGE_MARGIN_M) if fast else _line(name, car.dynamic, EDGE_MARGIN_M)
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
    return _with_room(track, lambda margin: _line(name, dynamic, margin))


def _with_room(track, line_at, margins=LINE_MARGINS_M, least=LEAST_ROOM_M):
    """The line of the first margin that leaves room on the road, or of the last."""
    for margin in margins:
        line = line_at(margin)
        if _least_room(track, line) >= least:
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
def plan_for(name: str, car, margin: float = MARGIN, fast: bool = False, world: World = World()) -> Plan:
    """`fast`: on the line of least lap time, with `margin` lowered as far as this circuit needs (see `clean_grip`).

    The corrected car and that of 2026 have one way only: their fastest line over all of the road that a driver uses, with
    the grip that each corner allowed in practice (practice.py); MARGIN is all of that. `world`: what is
    simulated beside the bare car, World.of(sim)."""
    if is_sharp(car):
        line = sharp_line(name, car, world.ground)
        return Plan(name, car, margin / MARGIN, line, fast=True, share=_practised(name, car, world))
    if not fast:
        return Plan(name, car, margin)
    grip = clean_grip(name, car)
    if grip is None:
        return Plan(name, car, margin)
    return Plan(name, car, margin * grip / MARGIN, _fast_line(name, car), fast=True)


def sharp_line(name: str, car, ground: bool = True):
    """The fastest over all of the usable road. The search can step across the point of a very tight hairpin (Shanghai); then a
    line that keeps more margin is taken."""
    road = usable(load_road(name, car), car, ground)
    return _with_room(road.track, lambda margin: cached_fast_line(road, car, margin), SHARP_MARGINS_M, -SHARP_BEYOND_M)


@lru_cache(maxsize=32)
def _practised(name: str, car, world: World) -> np.ndarray:
    line = sharp_line(name, car, world.ground)

    def driver(sim, shares):
        driver = ExpertDriver(sim, levels=[[Plan(name, car, 1.0, line, share=share) for share in shares]])
        driver.path = np.arange(sim.n_cars)
        return driver

    return practised(name, car, line, _along(load_road(name, car), line, car)[::-1], driver, world)


@lru_cache(maxsize=32)
def _fast_line(name: str, car):
    road = load_road(name, car)
    return _with_room(road.track, lambda margin: cached_fast_line(road, car, margin))


@lru_cache(maxsize=32)
def clean_grip(name: str, car, folder: Path = CLEAN) -> float | None:
    """Highest of CLEAN_GRIPS at which the expert stays on the road on the fast line, there and at all lower ones.

    None if there is none: use the usual line then. Driven once per circuit and car, afterwards read from `folder`.
    """
    line = _fast_line(name, car)
    what = repr((CLEAN_VERSION, CLEAN_GRIPS, CLEAN_LAPS, type(car).__name__, car)).encode() + line.points.tobytes()
    file = Path(folder) / f"{name}-{hashlib.sha256(what).hexdigest()[:16]}.json"
    try:
        clean = json.loads(file.read_text())["clean"]
        if len(clean) == len(CLEAN_GRIPS):
            return _highest(clean)
    except (OSError, ValueError, KeyError, TypeError):
        pass  # not there yet, or damaged: drive
    clean = _drive_clean(name, car, line)
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.part")  # so that nobody reads half a file
    part.write_text(json.dumps({"grips": CLEAN_GRIPS, "clean": clean}))
    os.replace(part, file)
    return _highest(clean)


def _highest(clean: list[bool]) -> float | None:
    best = None
    for grip, good in zip(CLEAN_GRIPS[::-1], clean[::-1]):
        if not good:
            break
        best = grip
    return best


def _drive_clean(name: str, car, line) -> list[bool]:
    """For each of CLEAN_GRIPS: did the car complete its laps without leaving the road?"""
    sim = BatchSim([name] * len(CLEAN_GRIPS), len(CLEAN_GRIPS), car)
    driver = ExpertDriver(sim, levels=[[Plan(name, car, grip, line) for grip in CLEAN_GRIPS]])
    while ((sim.laps < CLEAN_LAPS) & ~sim.off).any() and sim.t.max() < CLEAN_LIMIT_S:
        sim.step(driver.act())
    return [bool(x) for x in (sim.laps >= CLEAN_LAPS) & ~sim.off]


class ExpertDriver:
    """Drives every car of a BatchSim. `offset` is how far each is from the line (m, + = left of it).

    For races, `levels` gives several paths and grip levels instead: levels[level][path] is a Plan. The caller
    then sets per car `path`, `level` (may lie between two) and `most_accel` (m/s^2, negative makes it brake).
    `fast` picks the line of least lap time; with `levels` it has no effect, because those plans have their lines.
    """

    def __init__(self, sim: BatchSim, margin: float = MARGIN, levels: list[list[Plan]] | None = None, fast: bool = False):
        alone = not levels
        levels = levels or [[plan_for(name, sim.car, margin, fast, World.of(sim)) for name in sim.names]]
        self.sim, self.plans = sim, levels[0]
        self.path = sim.track_id if len(levels) == 1 else np.zeros(sim.n_cars, dtype=np.int64)
        size = max(len(p.line.s) for p in self.plans)
        pad = lambda get, plans=self.plans: np.stack([np.resize(get(p), size) for p in plans])
        self._n = np.array([len(p.line.s) for p in self.plans])
        self._gap = np.array([p.line.length for p in self.plans]) / self._n
        self.stations = [p.line.station_s.tolist() for p in self.plans]  # for a search of one place
        self._x, self._y = pad(lambda p: p.line.points[:, 0]), pad(lambda p: p.line.points[:, 1])
        self._bend, self._heading = pad(lambda p: p.line.curvature), pad(lambda p: p.heading)
        self._speeds = [pad(lambda p: p.speed, plans) for plans in levels]
        self._accels = [pad(lambda p: p.accel, plans) for plans in levels]
        self._slope = pad(lambda p: p.slope)
        self.margins = [[p.grip for p in plans] for plans in levels]
        self.own = None  # (first row of each car, speeds, accels) where cars differ, see sim/own_plans.py
        self.offset, self.level = np.zeros(sim.n_cars), np.zeros(sim.n_cars)
        self.most_accel = np.full(sim.n_cars, np.inf)
        self.aside = np.zeros((3, sim.n_cars))  # where to be beside the path: m to the left, m/s, m/s^2 (race/easing.py)
        self.throttle = np.ones(sim.n_cars)  # share of the traction to accelerate with
        self.releases_brakes = False  # in a slide, and steers against it; for cars that lose downforce by one (sim/airflow.py)
        self.brakes = np.ones(sim.n_cars)  # share of their torque that the discs give now: the pedal makes up for the rest
        self.trust = np.ones(sim.n_cars)  # share of the dry grip to steer, brake and accelerate with
        self.hands = SharpHands(sim) if is_sharp(sim.car) else None  # for the corrected car
        # sets `trust` itself and drives the plan as much slower; whoever gives `levels` does both
        self.feels_tyres = alone and self.hands is not None and sim.condition is not None

    @property
    def ideal_laps(self) -> np.ndarray:
        """Seconds of the perfect lap for each car's circuit, at the full grip."""
        return np.array([p.ideal_s for p in self.plans])[self.path]

    def _locate(self) -> np.ndarray:
        """Place on the line, as a fractional index. Searches near where the car is along the road."""
        sim, k = self.sim, self.path
        guess = np.empty(sim.n_cars, dtype=np.int64)
        for t in np.unique(k):
            guess[k == t] = np.searchsorted(self.plans[t].line.station_s, sim.s[k == t])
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

    def _own_plan(self, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Speed and acceleration that each car plans with for itself, for its grip level."""
        first, *tables = self.own
        low, share = np.floor(place).astype(int), place - np.floor(place)
        row, n = first + self.path, self._n[self.path]
        level = np.clip(self.level, 0.0, len(tables[0]) - 1.0)
        under = np.minimum(level.astype(int), max(len(tables[0]) - 2, 0))
        more, over = level - under, np.minimum(under + 1, len(tables[0]) - 1)
        at = lambda table, k: (1 - share) * table[k, row, low % n] + share * table[k, row, (low + 1) % n]
        return tuple((1 - more) * at(table, under) + more * at(table, over) for table in tables)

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
        if self.feels_tyres:
            self.trust, self.brakes = felt_grip(sim), felt_brakes(sim)
        bend = self._wanted_bend(v, place)
        if self.hands:
            self.hands.look(v, bend, self.trust)
        steer = self._steer(v, bend)
        ahead = place + PEDAL_PREVIEW_S * v / self._gap[k]
        if self.hands:   # the pedal acts at once: half a step ahead, but the speed is judged where the car is
            ahead = place + 0.5 * sim.dt * v / self._gap[k]
        here = place if self.hands else ahead
        planned, accel = ((self._planned(self._speeds, here), self._planned(self._accels, ahead)) if self.own is None
                          else (self._own_plan(here)[0], self._own_plan(ahead)[1]))
        if self.feels_tyres:
            planned, accel = planned * np.sqrt(self.trust), accel * self.trust
        gain = self.hands.params.speed_gain if self.hands else SPEED_GAIN
        want = np.minimum(accel + gain * (planned - v), self.most_accel)
        pedal = self._pedal(v, want, self._at(self._slope, place), 
                            v**2 * np.maximum(np.abs(self._at(self._bend, place)), np.abs(bend)))
        return np.clip(np.column_stack([steer / sim.steer_limit(), pedal]), -1, 1)

    def _astray(self, v, place) -> np.ndarray:
        """Angle (rad) between where the car moves and where its path goes, + to the left."""
        sim, k = self.sim, self.path
        near = np.floor(place).astype(int) % self._n[k]
        moving = sim.heading + (np.arctan2(sim.vy, v) if sim.car.dynamic else 0.0)
        return (moving - self._heading[k, near] - (place - np.floor(place)) * self._gap[k] * self._bend[k, near]
                + np.pi) % (2 * np.pi) - np.pi

    def beside_path(self) -> tuple[np.ndarray, np.ndarray]:
        """(m to the left of the path, m/s away from it to the left) of every car now."""
        v, place = np.maximum(self.sim.v, 1.0), self._locate()
        return self.offset, v * np.sin(self._astray(v, place))

    def _wanted_bend(self, v, place) -> np.ndarray:
        """Curvature to drive: the line's, plus what brings the car back to it, within what the tyres can do."""
        sim, k = self.sim, self.path
        away, drift, push = self.aside
        wrong = self._astray(v, place) - drift / v
        reach = LOOK_BASE_M + LOOK_PER_SPEED * v
        preview = self.hands.params.preview_s if self.hands else PREVIEW_S
        line = self._at(self._bend, place + preview * v / self._gap[k])
        off = np.clip(self.offset - away, -FARTHEST_M, FARTHEST_M)
        if self.hands:
            bend = line + push / v**2 + self.hands.returning(v, off, wrong)
        else:
            bend = line + push / v**2 - 2 * np.sin(wrong) / reach - 2 * off / reach**2
        limit = np.maximum(self.trust * sim.car.grip(v) / v**2, 1.05 * np.abs(line))  # banked corners allow more than a flat road
        return np.clip(bend, -limit, limit)

    def _steer(self, v, bend) -> np.ndarray:
        sim = self.sim
        if self.hands:
            return self.hands.steer(v, bend)
        steer = np.arctan(sim.car.wheelbase * bend)
        if sim.car.dynamic:  # its tyres need slip to turn the car
            slip = sim.force[:, FORCE["slip_rear"]] - sim.force[:, FORCE["slip_front"]]
            steer = steer + np.clip(slip, -MAX_SLIP, MAX_SLIP)
        return self._caught(steer) if self.releases_brakes else steer

    def _caught(self, steer) -> np.ndarray:
        """`steer`, turned back while the rear slides, and never so far that the front slides past its peak."""
        rear, front = self.sim.force[:, FORCE["slip_rear"]], self.sim.force[:, FORCE["slip_front"]]
        steer = steer + CATCH * (rear - np.clip(rear, -SAFE_SLIDE, SAFE_SLIDE))
        rolling = self.sim.steer + front  # the angle at which the front wheels would not slip at all
        return np.clip(steer, rolling - MOST_FRONT, rolling + MOST_FRONT)

    def _pedal(self, v, want, slope, sideways) -> np.ndarray:
        """Pedal for an acceleration (m/s^2, as felt on a level road plus the pull of the hill)."""
        sim, car = self.sim, self.sim.car
        if self.hands:
            return self.hands.pedal(v, want, slope, self.trust, self.throttle, self.brakes)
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
        push = np.minimum(force * v / car.power, car.traction_pedal(v, spare * self.trust) * held * self.throttle)
        most = self.trust * car._at("stop", v) * np.maximum(spare, BRAKE_KEPT) * car.mass * car.rotating
        brakes = np.maximum(force, -most) / (car.brake_force * self.brakes)
        if self.releases_brakes:
            beyond = slip - np.abs(sim.force[:, FORCE["slip_front"]])
            brakes = np.maximum(brakes, -1.0) * np.clip((SPINNING - beyond) / (SPINNING - OVERSTEER), 0.0, 1.0)
        return np.where(force >= 0, push, brakes)
