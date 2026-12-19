"""Reads what a viewer needs from a running Session or Race, after a step. It never changes the simulation.

Both have a `sim` (BatchSim). A Race also has `order`, `out` and `finish_time`; a Session has `labels`.
"""
from __future__ import annotations

import numpy as np

from . import replay
from .liveries import line_up

HISTORY = 4096          # steps of the leader's progress kept to measure gaps, about 200 s
RESTARTED_M = 50.0      # the leader is this far behind the leader before: a new round has begun


def circuit_id(name: str, dynamic: bool) -> str:
    """The realistic car drives the current layouts with hills, the simple car older flat ones (track/road.py)."""
    return f"{name}-{'current' if dynamic else 'classic'}"


class Ground:
    """Height and attitude of a car standing on the drawn road."""

    def __init__(self, road):
        from .terrain import drawn_height  # here, because reading a replay must not need the terrain's libraries
        track = road.track
        self._s, self._length = track.s, track.length
        self._height, _ = drawn_height(road)
        step = track.length / len(track.s)
        self._slope = (np.roll(self._height, -1) - np.roll(self._height, 1)) / (2 * step)
        self._tilt = np.tan(road.bank)
        self._along = np.unwrap(np.arctan2(track.tangent[:, 1], track.tangent[:, 0]))

    def under(self, s: np.ndarray, lateral: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(height, pitch, roll) of cars at these places."""
        height, slope, tilt = (np.interp(s, self._s, a, period=self._length) for a in (self._height, self._slope, self._tilt))
        angle = heading - np.interp(s, self._s, self._along)
        climb = slope * np.cos(angle) + tilt * np.sin(angle)
        lean = tilt * np.cos(angle) - slope * np.sin(angle)
        return height + lateral * tilt, np.arctan(climb), np.arctan(lean)


class Gaps:
    """Seconds behind the leader: how long ago the leader was where this car is now, as on television."""

    def __init__(self):
        self._metres, self._seconds = np.zeros(0), np.zeros(0)

    def update(self, distance: np.ndarray, active: np.ndarray, now: float) -> np.ndarray:
        if not active.any():
            return np.full(len(distance), np.nan)
        front = distance[active].max()
        if len(self._metres) and front < self._metres[-1] - RESTARTED_M:
            self._metres, self._seconds = np.zeros(0), np.zeros(0)
        if not len(self._metres) or front > self._metres[-1]:
            self._metres = np.append(self._metres, front)[-HISTORY:]
            self._seconds = np.append(self._seconds, now)[-HISTORY:]
        gap = now - np.interp(distance, self._metres, self._seconds)
        gap[active & (distance >= front)] = 0.0
        return np.where(active & (distance >= self._metres[0]), gap, np.nan)


class Capture:
    """One per circuit and field of cars: make a new one when `source.sim` is replaced."""

    def __init__(self, source):
        self.source, self.sim = source, source.sim
        self._ground, self._gaps = Ground(self.sim.roads[0]), Gaps()
        self._best = np.full(self.sim.n_cars, np.nan)
        self.count = 0

    def meta(self) -> dict:
        sim, car = self.sim, self.sim.car
        return {"track": sim.names[0], "circuit": circuit_id(sim.names[0], bool(car.dynamic)), "dt": sim.dt,
                "lap_length": sim.tracks[0].length, "laps": getattr(self.source, "laps", 0),
                "car_length": car.length, "car_width": car.width, "wheelbase": car.wheelbase,
                "cars": line_up(sim.n_cars, getattr(self.source, "labels", None))}

    def frame(self, rate: float = 1.0) -> replay.Frame:
        """The state now. Call it once after every step: time is counted from the number of calls."""
        sim, time = self.sim, self.count * self.sim.dt
        cars = np.zeros(sim.n_cars, replay.CAR)
        cars["x"], cars["y"], cars["heading"], cars["steer"], cars["speed"] = sim.x, sim.y, sim.heading, sim.steer, sim.v
        cars["height"], cars["pitch"], cars["roll"] = self._ground.under(sim.s, sim.lateral, sim.heading)
        cars["throttle"], cars["brake"] = np.maximum(sim.last_pedal, 0), np.maximum(-sim.last_pedal, 0)
        cars["distance"], cars["spawns"] = sim.s, sim.spawns % 65536
        cars["gear"] = sim.gear if sim.car.dynamic else replay.UNKNOWN
        self._tyres(cars)
        self._timing(cars, time)
        frame = replay.Frame(self.count, time, rate, cars)
        self.count += 1
        return frame

    def _tyres(self, cars: np.ndarray) -> None:
        condition = self.sim.condition
        cars["compound"] = replay.UNKNOWN if condition is None else condition.state.compound
        cars["tyre_laps"] = 0 if condition is None else condition.state.tyre_laps

    def _timing(self, cars: np.ndarray, time: float) -> None:
        sim, race = self.sim, self.source
        is_race = hasattr(race, "finish_time")
        out = race.out if is_race else sim.off
        done = ~np.isnan(race.finish_time) if is_race else np.zeros(sim.n_cars, dtype=bool)
        distance = sim.start + sim.travelled
        position = race.order.position if is_race else _positions(distance, ~out)
        self._best = np.fmin(self._best, sim.last_lap)
        gap = self._gaps.update(distance, position > 0, time)
        cars["position"], cars["gap_leader"], cars["gap_ahead"] = position, gap, _to_car_ahead(gap, position)
        cars["lap"], cars["lap_time"] = sim.laps + 1, sim.lap_clock
        cars["last_lap"], cars["best_lap"] = sim.last_lap, self._best
        cars["flags"] = replay.DRS * sim.drs + replay.OFF_TRACK * sim.off + replay.OUT * out + replay.FINISHED * done


def _positions(distance: np.ndarray, active: np.ndarray) -> np.ndarray:
    """1 = furthest; 0 for a car that is out."""
    position = np.zeros(len(distance), dtype=np.int64)
    order = np.argsort(-np.where(active, distance, -np.inf), kind="stable")
    position[order] = np.arange(1, len(distance) + 1)
    return np.where(active, position, 0)


def _to_car_ahead(gap: np.ndarray, position: np.ndarray) -> np.ndarray:
    by_place = np.full(len(gap) + 2, np.nan)
    running = position > 0
    by_place[position[running]] = gap[running]
    return np.where(position > 1, gap - by_place[np.maximum(position - 1, 0)], np.nan)
