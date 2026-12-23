"""Practice before a race: how much of its grip the car can really use in each corner, found out by driving there.

A plan from formulas asks for the same share of the grip everywhere. What a car holds depends on the corner: how fast the
bend tightens, whether it is braking or accelerating there, crests. As a real driver does on Friday, ours tries: many
copies of him drive the lap, each a little braver or more careful in every corner, and for each corner the fastest that
went well is kept. "Well": the rear did not slide away and the car stayed well inside the track limits, also with
a little less grip asked (no lucky single lap). In the end the lap is driven from many slightly wrong starts; a corner where
one of them goes wrong gets less. Kept on disk, worked out anew for another car, road or line.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from f1sim.car.rules_2026 import Car2026
from f1sim.track.fast_line import CACHE

from .airflow import Airflow
from .batch import BatchSim
from .dynamics import FORCE
from .engine_map import EngineMap
from .limit_plan import plan_speeds
from .limits import metres_beyond
from .ride import Ride
from .runoff import RunOff

FOLDER = CACHE.parent / "practice"
VERSION = 11             # raise it when the physics, the plan or the hands change
FIRST, TRIES = 0.95, (0.07, 0.03, 0.015, 0.01)   # share of the grip at first, and how far around the best it is tried
CARS_OUT = 24
LEAST, MOST = 0.80, 1.08 # share of the grip
MOST_SLIP = np.radians(9.0)      # of the rear; the tyre holds most at 8.2 [E]
LOST = np.radians(25.0)
MOST_BEYOND_M = 0.55     # from the white line to the middle of the car; at 1.0 the lap does not count [R]
ON_GRASS_M = -0.5        # the same where grass begins at the line: with 0.3 m of an outer wheel on it
LEAST_PART_M = 60.0      # a shorter part of the lap belongs to the next one
BLEND_M = 15.0           # over which the share goes from one part to the next
WRONG_M, WRONG_MPS, WRONG_RAD = 0.3, 0.5, 0.005   # spread of the starts of the last test [E]
FUEL_KG = 10.0
LESS, CHECKS = 0.005, 20  # taken off a part where it goes wrong, and how often the last test may be repeated
PATIENCE = 3             # failures in a row after which the fault is looked for one part further back [E]


@dataclass(frozen=True)
class World:
    """What a driver has to reckon with, and so what he practises with."""
    wearing: bool = False    # tyres, fuel and all that a race simulates (sim/full.py), here on fresh tyres and little fuel
    ground: bool = True      # RunOff: kerbs and asphalt beside the lines; without it there is grass, and no wheel leaves the road

    @classmethod
    def of(cls, sim) -> "World":
        return cls(sim.wearing is not None, sim.runoff is not None)


class Practice:
    def __init__(self, name: str, car, line, conditions, driver, world: World = World()):
        """`conditions`: (flap, hills) along the line. `driver(sim, plans)` makes a driver whose car c follows plans[c]."""
        self.name, self.car, self.line, self.conditions, self._driver = name, car, line, conditions, driver
        self._world, self._rng = world, np.random.default_rng(0)
        self.starts = parts(line, plan_speeds(line, car, 1.0, *conditions)[0])

    def share(self, values: np.ndarray) -> np.ndarray:
        """The share at every point of the line from one per part."""
        n, step = len(self.line.s), self.line.length / len(self.line.s)
        whole = values[(np.searchsorted(self.starts, np.arange(n), side="right") - 1) % len(self.starts)]
        reach = max(int(BLEND_M / step), 1)
        return np.mean([np.roll(whole, j) for j in range(-reach, reach + 1)], axis=0)

    def drive(self, values: np.ndarray, wrong: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(seconds, whether it went well) per car and part, for a flying lap with the shares `values` (cars, parts).

        The lap begins with its last part, which is driven again and timed at the end. A car that loses it is put back at the
        next part. nan: not timed, because of that or because the car came into the part from a mistake."""
        n, count = len(values), len(self.starts)
        sim = self._sim(n, wrong)
        driver = self._driver(sim, [self.share(v) for v in values])
        driver.feels_tyres = self._world.wearing
        length, places = sim.tracks[0].length, self.line.station_s[self.starts]
        order = np.concatenate([[count - 1], np.arange(count)])
        edges = np.append(0.0, np.append((places - places[-1]) % length, 2 * length)[:count])
        edges[-1] = length                                # where the k-th part driven begins, in m from the first
        edges = np.append(edges, length + edges[1])
        for c in range(n):
            self._put(sim, driver, c, order[0], wrong)
        now, part = 0.0, np.zeros(n, dtype=int)
        gone, since = np.zeros(n), np.full(n, np.nan)
        seconds, well = np.full((n, count), np.nan), np.ones((n, count), dtype=bool)
        fine, alive = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
        while alive.any() and now < 400.0:
            step = np.maximum(sim.step(driver.act()), 0.0)
            gone, now = gone + step, now + sim.dt
            slip = np.abs(sim.force[:, FORCE["slip_rear"]])
            bad = (slip > MOST_SLIP) | (metres_beyond(sim) > (MOST_BEYOND_M if self._world.ground else ON_GRASS_M)) | sim.off
            for c in np.flatnonzero(alive):
                k = part[c]
                fine[c] &= not bad[c]
                over = gone[c] >= edges[k + 1]
                if not over and not sim.off[c] and slip[c] < LOST:
                    continue
                at = now - sim.dt * (gone[c] - edges[k + 1]) / max(step[c], 1e-6)
                if k > 0:
                    well[c, order[k]] = fine[c]
                    seconds[c, order[k]] = at - since[c] if over else np.nan
                since[c] = at if over and fine[c] else np.nan
                if not over:
                    since[c], gone[c] = now, edges[k + 1]
                part[c], fine[c], alive[c] = k + 1, True, k < count
                if not over and alive[c]:
                    self._put(sim, driver, c, order[k + 1], wrong)
        return seconds, well

    def _sim(self, n: int, wrong: float) -> BatchSim:
        ground = [RunOff()] if self._world.ground else []
        if not self._world.wearing:
            return BatchSim([self.name], n, self.car, effects=ground)
        from .full import all_effects   # these need nearly all of the simulator
        from .motor_2026 import Motor2026
        if isinstance(self.car, Car2026):   # the other effects know the power unit of 2025
            effects = [EngineMap(), Motor2026(), *([Airflow()] if ground else []), *ground, Ride()]
        else:
            effects = [e for e in all_effects(corrected=True) if ground or not isinstance(e, RunOff)]
        sim = BatchSim([self.name], n, self.car, wearing=True, effects=effects)
        most = sim.condition.car_params[0].max_fuel
        for c in range(n):   # in the last test also with much fuel, for a race
            sim.fit(c, fuel=FUEL_KG + wrong * (most - FUEL_KG) * c / n)
        return sim

    def _put(self, sim, driver, c: int, part: int, wrong: float) -> None:
        """Car c to the start of a part at the planned speed, or `wrong` times a bit beside all that."""
        at, some = int(self.starts[part]), wrong * self._rng.normal(size=3)
        sim.place(c, self.line.station_s[at], float(self.line.offset[at]) + WRONG_M * some[0],
                  driver.plans[c].speed[at] - 1.0 + WRONG_MPS * some[1], self._angle(at, sim) + WRONG_RAD * some[2])

    def _angle(self, at: int, sim) -> float:
        """Heading of the line against that of the road, rad."""
        a, b = self.line.points[at], self.line.points[(at + 1) % len(self.line.points)]
        road = sim.tracks[0].pose_at(self.line.station_s[at])[2]
        return (np.arctan2(*(b - a)[::-1]) - road + np.pi) % (2 * np.pi) - np.pi

    def run(self) -> np.ndarray:
        """The best share of every part."""
        best = np.full(len(self.starts), FIRST)
        for spread in TRIES:
            for turn in range(2):   # every other part at a time: what one does shows in the next, which stays as it was
                mine = np.arange(len(best)) % 2 == turn
                tried = np.linspace(-spread, spread, CARS_OUT)
                values = best + np.column_stack([self._rng.permutation(tried) for _ in best]) * mine
                seconds, well = self.drive(np.clip(values, LEAST, MOST))
                seconds, well = seconds + np.roll(seconds, -1, axis=1), well & np.roll(well, -1, axis=1)
                for j in np.flatnonzero(mine):
                    best[j] = _fastest(np.clip(values[:, j], LEAST, MOST), seconds[:, j], well[:, j])
        row = np.zeros(len(best), dtype=int)
        for _ in range(CHECKS):
            failed = ~self.drive(np.tile(best, (CARS_OUT, 1)), wrong=1.0)[1].all(axis=0)
            if not failed.any():
                break
            row = np.where(failed, row + 1, 0)
            best = np.maximum(best - LESS * _to_blame(row), LEAST)
        return best


def _to_blame(row) -> np.ndarray:
    """Parts that have to be driven with less, from how often in a row each has gone wrong: that part and the one before it,
    and further back the longer that does not help. Mexico City: too late on the brakes for the first corner spoils the third."""
    n, blame = len(row), np.zeros(len(row), dtype=bool)
    for j in np.flatnonzero(row):
        blame[(j - np.arange(min(2 + (row[j] - 1) // PATIENCE, n))) % n] = True
    return blame


def _fastest(shares, seconds, well) -> float:
    """The share with the least time, neighbours taken together, of those below which nothing went wrong."""
    order = np.argsort(shares)
    shares, seconds, well = shares[order], seconds[order], well[order]
    sound = shares < np.append(shares[~well], np.inf)[0]
    use = sound & np.isfinite(seconds)
    if use.sum() < 3:
        return float(shares[0])
    smooth = np.convolve(seconds[use], np.ones(3) / 3, mode="valid")
    return float(shares[use][1 + int(np.argmin(smooth))])


def parts(line, speed: np.ndarray) -> np.ndarray:
    """Points of the line where a part begins: the tops of speed, from which it is braked for the next corner, and the
    slowest points between them, from which it is driven out."""
    reach = max(int(LEAST_PART_M / 2 * len(speed) / line.length), 1)
    around = [np.roll(speed, j) for j in range(-reach, reach + 1)]
    turns = np.flatnonzero((speed >= np.max(around, axis=0)) | (speed <= np.min(around, axis=0)))
    keep = [int(turns[0])]
    for i in turns[1:]:
        if (i - keep[-1]) * line.length / len(speed) > LEAST_PART_M / 2:
            keep.append(int(i))
    return np.array(keep)


def practised(name: str, car, line, conditions, driver, world: World = World(), folder: Path = FOLDER) -> np.ndarray:
    """The share of the grip at every point of the line, from `folder` if it has been driven before."""
    practice = Practice(name, car, line, conditions, driver, world)
    what = repr((VERSION, world, TRIES, CARS_OUT, type(car).__name__, car)).encode() + line.points.tobytes()
    file = Path(folder) / f"{name}-{hashlib.sha256(what).hexdigest()[:16]}.json"
    try:
        values = np.array(json.loads(file.read_text())["shares"], dtype=float)
        if values.shape == practice.starts.shape and np.isfinite(values).all():
            return practice.share(values)
    except (OSError, ValueError, KeyError, TypeError):
        pass  # not there yet, or damaged: drive
    values = practice.run()
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.part")  # so that nobody reads half a file
    part.write_text(json.dumps({"shares": values.tolist()}))
    os.replace(part, file)
    return practice.share(values)
