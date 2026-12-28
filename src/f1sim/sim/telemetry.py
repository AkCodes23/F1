"""What a pit wall would monitor, read from a BatchSim after each step.

Opt-in: training never creates a Telemetry, so it costs nothing there. `channels(car)` lists what a car
has. One with a `read` function is computed from the simulation. One without is something a real car
measures but that car model does not simulate; it is declared and never given a value. To add a channel
once the physics exists, give it a `read` function; logs and panels pick it up.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Callable

import numpy as np

from f1sim.car.params import GRAVITY

from .dynamics import FORCE
from .telemetry_files import LogFiles

MIN_BRAKING_W = 1e3  # below this the split between the axles means nothing
MIN_AIR_N = 500.0    # downforce below which its split and its price in drag mean nothing: a car that hardly moves
SECTORS = 3  # equal thirds of the lap: the official timing lines are not in the track data


@dataclass(frozen=True)
class Channel:
    name: str
    group: str
    unit: str
    about: str
    read: Callable | None = None  # (Step) -> one value per car

    @property
    def modelled(self) -> bool:
        return self.read is not None


@dataclass(frozen=True)
class Step:
    """One recorded instant, with the rates of change since the previous one."""
    sim: object
    accel: np.ndarray      # m/s^2 along the car, NaN on the first sample after a spawn
    yaw_rate: np.ndarray   # rad/s
    stint: np.ndarray
    lap: np.ndarray
    sector: np.ndarray
    lap_time: np.ndarray
    delta: np.ndarray
    delta_last: np.ndarray


def _track_angle(step: Step) -> np.ndarray:
    sim = step.sim
    tangents = np.array([sim.tracks[k].tangent[i] for k, i in zip(sim.track_id, sim.near)])
    off = sim.heading - np.arctan2(tangents[:, 1], tangents[:, 0])
    return np.degrees((off + np.pi) % (2 * np.pi) - np.pi)


def _steer_demand(step: Step) -> np.ndarray:
    sim = step.sim
    return 100 * sim.v**2 * np.abs(np.tan(sim.steer)) / sim.car.wheelbase / sim.car.grip(sim.v)


def _turned(after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """rad, the short way round: a heading may jump by a full turn."""
    return (after - before + np.pi) % (2 * np.pi) - np.pi


def enough_air(step: Step, values) -> np.ndarray:
    return np.where(step.sim.force[:, FORCE["downforce"]] > MIN_AIR_N, values, np.nan)


def _power(step: Step) -> np.ndarray:
    """Pedals only: what is left of the acceleration once drag and rolling resistance are taken out."""
    car, v = step.sim.car, step.sim.v
    return (step.accel + car.drag * v**2 + car.rolling) * v


def _force(name: str, scale: float = 1.0) -> Callable:
    return lambda step: scale * step.sim.force[:, FORCE[name]]


def _net_power(step: Step) -> np.ndarray:
    f = step.sim.force
    return (f[:, FORCE["engine_w"]] - f[:, FORCE["brake_front_w"]] - f[:, FORCE["brake_rear_w"]]) / step.sim.mass


def _brake_share(step: Step) -> np.ndarray:
    front, rear = step.sim.force[:, FORCE["brake_front_w"]], step.sim.force[:, FORCE["brake_rear_w"]]
    total = front + rear
    return np.where(total > MIN_BRAKING_W, 100 * front / np.maximum(total, 1.0), np.nan)


def _aero_balance(step: Step) -> np.ndarray:
    """For the car as built; effects that move the balance list their own channel of this name, which replaces it."""
    front = step.sim.car.aero_front
    rear = (1 - front) * np.where(step.sim.drs, step.sim.car.drs_rear_lift, 1.0)
    return enough_air(step, 100 * front / (front + rear))


def _lift_to_drag(step: Step) -> np.ndarray:
    force = step.sim.force
    return enough_air(step, force[:, FORCE["downforce"]] / np.maximum(force[:, FORCE["drag"]], 1.0))


CORNERS = {"fl": "front left", "fr": "front right", "rl": "rear left", "rr": "rear right"}
COMMON: tuple[Channel, ...] = (
    Channel("stint", "timing", "", "counts up each time the car is put back on track", lambda p: p.stint),
    Channel("time", "timing", "s", "since the car was placed", lambda p: p.sim.t),
    Channel("lap", "timing", "", "lap being driven; 0 before first crossing the line", lambda p: p.lap),
    Channel("lap_time", "timing", "s", "since the line was crossed", lambda p: p.lap_time),
    Channel("sector", "timing", "", "1 to 3, equal thirds of the lap", lambda p: p.sector),
    Channel("delta", "timing", "s", "to the best flying lap at the same place; + is slower", lambda p: p.delta),
    Channel("delta_last", "timing", "s", "to the lap before, if that was a full flying lap; + is slower", lambda p: p.delta_last),
    Channel("speed", "motion", "km/h", "forwards or backwards", lambda p: np.abs(p.sim.v) * 3.6),
    Channel("long_g", "motion", "g", "+ accelerating, - braking", lambda p: p.accel / GRAVITY),
    Channel("lat_g", "motion", "g", "+ turning left", lambda p: p.sim.v * p.yaw_rate / GRAVITY),
    Channel("yaw_rate", "motion", "deg/s", "+ turning left", lambda p: np.degrees(p.yaw_rate)),
    Channel("throttle", "driver", "%", "", lambda p: 100 * np.maximum(p.sim.last_pedal, 0)),
    Channel("brake", "driver", "%", "", lambda p: 100 * np.maximum(-p.sim.last_pedal, 0)),
    Channel("steer_input", "driver", "%", "+ left", lambda p: 100 * p.sim.last_steer),
    Channel("steer_angle", "driver", "deg", "at the road wheels, + left", lambda p: np.degrees(p.sim.steer)),
    Channel("grip_used", "grip", "%", "share of the grip available; of the busier axle where there are two", lambda p: 100 * p.sim.load),
    Channel("grip_limit", "grip", "g", "grip of the car as built at this speed, on new tyres and a dry road", lambda p: p.sim.car.grip(p.sim.v) / GRAVITY),
    Channel("aero_grip", "grip", "g", "part of grip_limit that comes from speed",
            lambda p: (p.sim.car.grip(p.sim.v) - p.sim.car.grip(0.0)) / GRAVITY),
    Channel("distance", "position", "m", "along the centreline from the line", lambda p: p.sim.s),
    Channel("x", "position", "m", "", lambda p: p.sim.x),
    Channel("y", "position", "m", "", lambda p: p.sim.y),
    Channel("offset", "position", "m", "from the centreline, + left", lambda p: p.sim.lateral),
    Channel("edge_left", "position", "m", "to the left track limit", lambda p: p.sim.left - p.sim.lateral),
    Channel("edge_right", "position", "m", "to the right track limit", lambda p: p.sim.right + p.sim.lateral),
    Channel("track_angle", "position", "deg", "heading relative to the track, + left", _track_angle),
    Channel("off_track", "position", "", "1 when past a track limit", lambda p: p.sim.off),
)
SIMPLE: tuple[Channel, ...] = (
    Channel("steer_demand", "grip", "%", "cornering asked for; above 100 the car understeers", _steer_demand),
    Channel("drag", "power", "g", "deceleration from air resistance", lambda p: p.sim.car.drag * p.sim.v**2 / GRAVITY),
    Channel("power", "power", "W/kg", "+ engine, - brakes, per kg of car", _power),
)
# Two axles, not four wheels: left and right are lumped, so nothing here may fill a per-wheel channel.
DYNAMIC: tuple[Channel, ...] = (
    Channel("drag", "power", "g", "deceleration from air resistance",
            lambda p: p.sim.force[:, FORCE["drag"]] / p.sim.mass / GRAVITY),
    Channel("power", "power", "W/kg", "+ engine, - brakes, per kg of car", _net_power),
    Channel("engine_power", "power", "kW", "at the rear wheels, engine and electric motor together", _force("engine_w", 1e-3)),
    Channel("gear", "engine", "", "1 to 8", lambda p: p.sim.gear),
    Channel("rpm", "engine", "rpm", "engine speed", lambda p: p.sim.rpm),
    Channel("drs", "aero", "", "1 when the rear wing flap is open", lambda p: p.sim.drs),
    Channel("downforce", "aero", "kN", "", _force("downforce", 1e-3)),
    Channel("air_drag", "aero", "kN", "", _force("drag", 1e-3)),
    Channel("lift_to_drag", "aero", "", "downforce per drag", _lift_to_drag),
    Channel("aero_balance", "aero", "%", "share of the downforce on the front axle", _aero_balance),
    Channel("brake_share", "brakes", "%", "share of the disc braking done in front, only while braking; the motor brakes the rear too", _brake_share),
    Channel("car_mass", "chassis", "kg", "with driver and fuel", lambda p: p.sim.mass),
    Channel("body_slip", "motion", "deg", "angle between where the car points and where it goes, + moving left",
            lambda p: np.degrees(np.arctan2(p.sim.vy, np.maximum(np.abs(p.sim.v), 1.0)))),
    *(Channel(f"{name}_{axle}", group, unit, f"{about}, {axle} axle", _force(f"{column}_{axle}{end}", scale))
      for name, column, end, group, unit, scale, about in (
          ("axle_load", "load", "", "axles", "kN", 1e-3, "weight and downforce carried"),
          ("axle_slip", "slip", "", "axles", "deg", 180 / np.pi, "tyre slip angle"),
          ("axle_used", "used", "", "axles", "%", 100, "share of the tyres' grip in use"),
          ("brake_power", "brake", "_w", "brakes", "kW", 1e-3, "heat going into the brakes"),
          ("tyre_power", "friction", "_w", "tyres", "kW", 1e-3, "heat from the tyres sliding sideways"))
      for axle in ("front", "rear")),
)


def _state(name: str, scale: float = 1.0) -> Callable:
    return lambda step: scale * getattr(step.sim.condition.state, name)


def _output(name: str, scale: float = 1.0) -> Callable:
    return lambda step: scale * getattr(step.sim.condition.outputs, name)


def _ers_charge(step: Step) -> np.ndarray:
    condition = step.sim.condition
    return 100 * condition.state.charge / np.array([p.store_capacity for p in condition.car_params])


WEARING: tuple[Channel, ...] = (  # only with BatchSim(wearing=True)
    *(Channel(f"axle_{name}_{axle}", group, unit, f"{about}, {axle} axle", _state(f"{column}_{axle}", scale))
      for name, column, group, unit, scale, about in (
          ("tyre_temp", "surface", "tyres", "C", 1, "tyre surface temperature"),
          ("tyre_core", "core", "tyres", "C", 1, "temperature inside the tyre"),
          ("tyre_grain", "grain", "tyres", "%", 100, "surface torn by sliding while cold"),
          ("tyre_wear", "wear", "tyres", "%", 100, "tyre life used; 100 is the end of a normal stint"),
          ("brake_temp", "disc", "brakes", "C", 1, "disc temperature"))
      for axle in ("front", "rear")),
    *(Channel(f"axle_{name}_{axle}", group, "%", f"{about}, {axle} axle", _output(f"{column}_{axle}", 100))
      for name, column, group, about in (
          ("tyre_grip", "grip", "tyres", "grip left by temperature, wear and graining"),
          ("brake_bite", "brake", "brakes", "braking left by the disc temperature"))
      for axle in ("front", "rear")),
    Channel("tyre_km", "tyres", "km", "distance on this set", _state("tyre_distance", 1e-3)),
    Channel("ers_used_lap", "ERS", "MJ", "taken from the battery by the motor this lap", _state("deployed", 1e-6)),
    Channel("ers_recovered_lap", "ERS", "MJ", "put into the battery in braking this lap", _state("harvested", 1e-6)),
    Channel("turbine_power", "ERS", "kW", "from the exhaust turbine, into the battery or straight to the motor",
            lambda p: (p.sim.condition.outputs.mguh_power + p.sim.condition.outputs.mguh_direct_power) / 1e3),
    Channel("compound", "tyres", "", "0 soft, 1 medium, 2 hard, 3 intermediate, 4 wet", _state("compound")),
    Channel("tyre_laps", "tyres", "", "laps on this set", _state("tyre_laps")),
    Channel("fuel_mass", "fuel", "kg", "fuel on board", _state("fuel")),
    Channel("fuel_flow", "fuel", "kg/h", "fuel flow", lambda p: p.sim.condition.outputs.fuel_flow),
    Channel("ers_charge", "ERS", "%", "battery state of charge", _ers_charge),
    Channel("ers_deploy", "ERS", "kW", "electric power, + deploying", lambda p: p.sim.condition.outputs.ers_power / 1e3),
)
WISHED: tuple[Channel, ...] = (  # what a real car also measures
    *(Channel(f"{kind}_{c}", group, unit, f"{about}, {where}")
      for kind, group, unit, about in (("tyre_temp", "tyres", "C", "surface temperature"),
                                       ("tyre_core", "tyres", "C", "temperature inside"),
                                       ("tyre_wear", "tyres", "%", "tread used"),
                                       ("tyre_pressure", "tyres", "psi", "pressure"),
                                       ("tyre_slip", "tyres", "deg", "slip angle"),
                                       ("brake_temp", "brakes", "C", "disc temperature"),
                                       ("ride_height", "chassis", "mm", "floor to road"))
      for c, where in CORNERS.items()),
    Channel("engine_temp", "engine", "C", "coolant temperature"),
    Channel("fuel_mass", "fuel", "kg", "fuel on board"),
    Channel("fuel_flow", "fuel", "kg/h", "fuel flow"),
    Channel("ers_charge", "ERS", "%", "battery state of charge"),
    Channel("ers_deploy", "ERS", "kW", "electric power, + deploying"),
)


# What a car does not do while something else moves it, such as the pit lane: nothing updates these then
IDLE = {"ers_deploy", "turbine_power", "fuel_flow", "grip_used"}


def channels(car, wearing: bool = False, extra: tuple[Channel, ...] = ()) -> tuple[Channel, ...]:
    """Every channel for this car: the ones it computes, then the ones it lacks. A name listed again in `extra`
    replaces the earlier one: the effect knows better."""
    own, other = (DYNAMIC, SIMPLE) if car.dynamic else (SIMPLE, DYNAMIC)
    computed = tuple({ch.name: ch for ch in COMMON + own + (WEARING if wearing else ()) + extra}.values())
    have = {ch.name for ch in computed}
    lacking = [replace(ch, read=None) for ch in other if ch.name not in have]
    return computed + tuple(lacking) + tuple(ch for ch in WISHED if ch.name not in have)


@dataclass(frozen=True)
class Lap:
    time: float
    sectors: tuple[float, ...]
    standing: bool  # started from the grid instead of at speed


@dataclass
class _Timing:
    """Line and sector crossings of one car since it was last placed."""
    next_mark: int
    marks: dict[int, float] = field(default_factory=dict)  # sector boundary number -> time
    trace: list[tuple[float, float]] = field(default_factory=list)  # (metres into the lap, seconds)


class Telemetry:
    """Call `record()` after each `sim.step`. Give `folder` to also write CSV files as it goes."""

    def __init__(self, sim, keep: int | None = None, folder: Path | None = None, labels=None, extra=()):
        """`extra`: channels of something around the simulation, such as race_channels(race)."""
        self.sim, n = sim, sim.n_cars
        extra = (*(ch for effect in sim.effects for ch in effect.channels()), *extra)
        self.channels = channels(sim.car, sim.wearing is not None, extra)
        self._read = [ch for ch in self.channels if ch.modelled]
        self._column = {ch.name: i for i, ch in enumerate(self._read)}
        self._idle = [i for name, i in self._column.items() if name in IDLE]
        self.events: deque = deque(maxlen=None if keep is None else 200)
        self._rows = [deque(maxlen=keep) for _ in range(n)]
        self._laps: list[list[Lap]] = [[] for _ in range(n)]
        self._reference, self._last = [None] * n, [None] * n  # best and latest flying lap as (metres, seconds) arrays
        self._stint, self._seen = np.zeros(n, dtype=int), np.full(n, -1)
        self._was_off = np.zeros(n, dtype=bool)
        self._carried = sim.held.copy()
        self.live = np.zeros(n, dtype=bool)  # cars whose latest values are of this moment
        self._v, self._heading, self._t, self._progress = (np.full(n, np.nan) for _ in range(4))
        self._timing = [_Timing(0) for _ in range(n)]
        self._files = LogFiles(folder, n, labels, self.channels) if folder else None

    def record(self) -> None:
        sim = self.sim
        for c in np.flatnonzero(sim.spawns != self._seen):
            self._begin_stint(c)
        moved = self.live = sim.t > self._t  # cars that are out or finished are not simulated and not logged
        dt = np.where(moved, sim.t - self._t, np.nan)
        progress = sim.start + sim.travelled
        timed = np.zeros((5, sim.n_cars))  # as _lap_state gives them
        for c in np.flatnonzero(moved):
            if not sim.off[c]:
                self._time_marks(c, progress[c])
            timed[:, c] = self._lap_state(c, progress[c])
        step = Step(sim, (sim.v - self._v) / dt, _turned(sim.heading, self._heading) / dt, self._stint, *timed)
        values = np.column_stack([np.asarray(ch.read(step), dtype=np.float64) for ch in self._read])
        values[np.ix_(self._carried, self._idle)] = 0.0
        self._carried = sim.held.copy()  # who will be moved by something else in the next step
        for c in np.flatnonzero(moved):
            self._rows[c].append(values[c])
            if self._files:
                self._files.row(c, values[c])
            if sim.off[c] and not self._was_off[c] and not sim.held[c]:  # held: in the pit lane
                self._event(c, "off track")
        self._was_off = sim.off.copy()
        self._v, self._heading, self._t, self._progress = sim.v.copy(), sim.heading.copy(), sim.t.copy(), progress

    def _begin_stint(self, c: int) -> None:
        sim = self.sim
        self._seen[c] = sim.spawns[c]
        self._stint[c] += 1
        self._v[c] = self._heading[c] = np.nan  # the state at the spawn itself was not recorded
        self._t[c], self._progress[c], self._was_off[c] = 0.0, sim.start[c], False
        third = self._length(c) / SECTORS
        self._timing[c] = _Timing(int(np.floor(sim.start[c] / third)) + 1)
        if sim.start[c] == 0:
            self._timing[c].marks[0] = 0.0

    def _length(self, c: int) -> float:
        return self.sim.tracks[self.sim.track_id[c]].length

    def _time_marks(self, c: int, progress: float) -> None:
        """Time every sector boundary passed in this step, interpolated to the crossing."""
        timing, third, before = self._timing[c], self._length(c) / SECTORS, self._progress[c]
        while progress >= timing.next_mark * third and progress > before:
            k = timing.next_mark
            share = (k * third - before) / (progress - before)
            timing.marks[k] = self._t[c] + share * (self.sim.t[c] - self._t[c])
            timing.next_mark += 1
            if k % SECTORS == 0:
                self._finish_lap(c, k)

    def _finish_lap(self, c: int, k: int) -> None:
        timing = self._timing[c]
        times = [timing.marks.get(k - i) for i in range(SECTORS, -1, -1)]
        trace, timing.trace, self._last[c] = timing.trace, [], None
        if None in times:  # the car joined part-way round this lap
            return
        lap = Lap(float(times[-1] - times[0]), tuple(float(b - a) for a, b in zip(times, times[1:])),
                  standing=bool(times[0] == 0.0))
        best = self.best_lap(c)
        self._laps[c].append(lap)
        self._event(c, "lap", lap_time=round(lap.time, 3), sectors=[round(x, 3) for x in lap.sectors], standing=lap.standing)
        if lap.standing:
            return
        self._last[c] = np.array(trace + [(self._length(c), lap.time)]).T
        if best is None or lap.time < best:
            self._reference[c] = self._last[c]

    def _lap_state(self, c: int, progress: float) -> tuple[float, ...]:
        timing, length = self._timing[c], self._length(c)
        sector = (timing.next_mark - 1) % SECTORS + 1
        line = (timing.next_mark - 1) // SECTORS * SECTORS
        if line not in timing.marks:
            return 0, sector, np.nan, np.nan, np.nan
        metres, seconds = progress - line / SECTORS * length, self.sim.t[c] - timing.marks[line]
        timing.trace.append((metres, seconds))
        deltas = (np.nan if ref is None else seconds - np.interp(metres, *ref) for ref in (self._reference[c], self._last[c]))
        return line // SECTORS + 1, sector, seconds, *deltas

    def _event(self, c: int, event: str, **details) -> None:
        sim = self.sim
        entry = {"car": int(c), "event": event, "stint": int(self._stint[c]), "time": round(float(sim.t[c]), 3),
                 "distance": round(float(sim.s[c]), 1), "speed": round(float(sim.v[c] * 3.6), 1), **details}
        self.events.append(entry)
        if self._files:
            self._files.event(entry)

    def laps(self, c: int) -> list[Lap]:
        return list(self._laps[c])

    def best_lap(self, c: int) -> float | None:
        """Best flying lap; a lap from a standing start is not comparable."""
        return min((lap.time for lap in self._laps[c] if not lap.standing), default=None)

    def forget_laps(self, c: int) -> None:
        """Start the lap list again, for example when another driver takes over the car.

        The lap in progress was started by the previous driver, so it will not count either.
        """
        self._laps[c], self._reference[c], self._last[c] = [], None, None
        self.void_lap(c)

    def void_lap(self, c: int) -> None:
        """The lap in progress will not count."""
        self._timing[c].marks.clear()

    def latest(self, c: int) -> dict[str, float]:
        rows = self._rows[c]
        return dict(zip(self._column, rows[-1])) if rows else {}

    def table(self, c: int) -> dict[str, np.ndarray]:
        """Every kept sample of one car, one array per modelled channel."""
        rows = np.array(self._rows[c]).reshape(-1, len(self._read))
        return {name: rows[:, i] for name, i in self._column.items()}

    def recent(self, c: int, names, samples: int) -> dict[str, np.ndarray]:
        """The last samples of a few channels: the whole log is large, and charts are drawn many times a second."""
        rows = self._rows[c]
        last = list(islice(reversed(rows), samples))[::-1]
        return {name: np.array([row[self._column[name]] for row in last]) for name in names}

    def close(self) -> None:
        if self._files:
            self._files.close()
