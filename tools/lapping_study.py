"""How often cars touch while one laps another: a field in which half the cars are a lap down, some of them damaged.

    uv run python tools/lapping_study.py Spielberg 0 20 [laps=2] [out=lapping.jsonl]      circuit, first seed, seeds

One JSON line per seed. A full race has too few such meetings to judge a change; here 8 quick cars go round among 8 that are a lap
behind and 2 to 8% short of grip. Two of those are hurt (floor, suspension, a weak engine), as after a touch, and two creep round on a
flat tyre. No pit stops, and yellow flags only, so that one accident does not end the lapping. The scenario is made up [E]; compare versions with it, not with real races.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from f1sim.race.control import ControlParams, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.models import ModelDrivers
from f1sim.race.realism import SEASON
from f1sim.race.saving import Saving
from f1sim.sim.damage import ENGINE
from f1sim.sim.pressure import Pressures

CARS, LAPS = 16, 12
AGAIN_S = 2.0          # touches of the same two cars closer together than this are one
NEAR_M = 8.0
OUT_S = 1.0            # a car that goes out this soon after a touch went out through it


def field(track: str, seed: int):
    """Quick cars on lap 4, slow ones on lap 3 between them, all at speed."""
    rng = np.random.default_rng([seed, 77])
    race = full_race(track, CARS, LAPS, seed=seed, realism=SEASON)
    race.pits.closed = True
    lap, half = race.sim.tracks[0].length, CARS // 2
    pace = np.concatenate([rng.uniform(0.97, 1.0, half), rng.uniform(0.92, 0.955, half)])
    at = (np.arange(CARS) + rng.uniform(-0.25, 0.25, CARS)) * lap / CARS + 300.0
    ideal = race.pits._ideal
    for k in range(CARS):
        c = k // 2 + half * (k % 2)
        speed = float(np.interp(at[k] % lap, race.pits._at, ideal, period=lap))
        race.place(c, (3 - k % 2) * lap + at[k], 0.0, 0.7 * speed)
    for c in (half, half + 1):
        race.damage.floor[c], race.damage.suspension[c] = rng.uniform(0.5, 1.0), rng.uniform(0.2, 0.8, 4)
        race.damage.failed[c, ENGINE] = rng.random() < 0.5
    pressures = next(e for e in race.sim.effects if isinstance(e, Pressures))
    for c in (half + 2, half + 3):
        pressures.puncture(c, int(rng.integers(4)))
    control = RaceControl(race, ControlParams(neutralise=False))
    return race, control, ModelDrivers(race, control, [None] * CARS, saving=Saving(race), pace=pace, fast=True)


class Touches:
    """Every new touch: time, the two cars, place, speeds, whether one was lapping the other."""

    def __init__(self, race):
        self.race, self.seen, self.last = race, [], {}
        self._hits = race.hits.copy()

    def update(self) -> None:
        race, sim = self.race, self.race.sim
        hit = np.flatnonzero(race.hits > self._hits)
        self._hits = race.hits.copy()
        for i, a in enumerate(hit):
            for b in hit[i + 1:]:
                if np.hypot(sim.x[a] - sim.x[b], sim.y[a] - sim.y[b]) > NEAR_M:
                    continue
                before = self.last.get((a, b), -np.inf)
                self.last[a, b] = race.t
                if race.t - before > AGAIN_S:
                    apart = abs(race.distance[a] - race.distance[b])
                    self.seen.append(dict(t=round(race.t, 2), cars=[int(a), int(b)], s=round(float(sim.s[a])),
                                          v=[round(float(sim.v[a]), 1), round(float(sim.v[b]), 1)],
                                          lapping=bool(apart > sim.tracks[0].length / 2), out=[]))

    def went_out(self, cars) -> list[int]:
        """Cars that went out without a touch; the others are noted at their touch."""
        alone = []
        for c in cars:
            mine = [e for e in self.seen if c in e["cars"] and self.race.t - self.last[tuple(e["cars"])] < OUT_S]
            if mine:
                mine[-1]["out"].append(int(c))
            else:
                alone.append(int(c))
        return alone


def run(track: str, seed: int, laps: float) -> dict:
    began = time.time()
    race, control, drivers = field(track, seed)
    touches, alone, was, blue, passed = Touches(race), [], race.out.copy(), 0.0, 0
    lap = race.sim.tracks[0].length
    ahead = np.floor((race.distance[None] - race.distance[:, None]) / lap)
    longest = laps * race.pits.model.base * 1.1
    while race.t < longest:
        race.step(drivers.act())
        control.update()
        touches.update()
        alone += touches.went_out(np.flatnonzero(race.out & ~was))
        was = race.out.copy()
        blue += float(control.blue.sum()) * race.sim.dt
        now = np.floor((race.distance[None] - race.distance[:, None]) / lap)
        passed += int(((now > ahead) & ~race.out & ~race.out[:, None]).sum())
        ahead = np.maximum(now, ahead)
    return dict(track=track, seed=seed, passed=passed, blue_s=round(blue, 1), touches=touches.seen, out_alone=alone,
                penalties=[e.reason for e in control.log if e.penalty], quick_m=float(race.distance[:CARS // 2][~race.out[:CARS // 2]].mean()),
                wall=round(time.time() - began, 1))


def summary(rows: list[dict]) -> str:
    seen = [e for r in rows for e in r["touches"]]
    count = lambda lapping: (sum(e["lapping"] == lapping for e in seen), sum(e["lapping"] == lapping and bool(e["out"]) for e in seen),
                             sum(len(e["out"]) for e in seen if e["lapping"] == lapping))
    return (f"{rows[0]['track']}: {len(rows)} seeds, {sum(r['passed'] for r in rows)} lappings, "
            "lapping touches/crashes/cars out %d/%d/%d, others %d/%d/%d" % (*count(True), *count(False))
            + f", out alone {sum(len(r['out_alone']) for r in rows)}, blue {sum(r['blue_s'] for r in rows):.0f} s, "
              f"blue-flag penalties {sum('blue' in p for r in rows for p in r['penalties'])}, "
              f"quick cars drove {np.mean([r['quick_m'] for r in rows]):.0f} m")


def main() -> None:
    track, first, seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    laps = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    rows = []
    with open(sys.argv[5] if len(sys.argv) > 5 else "lapping.jsonl", "a", encoding="utf-8") as out:
        for seed in range(first, first + seeds):
            rows.append(run(track, seed, laps))
            out.write(json.dumps(rows[-1]) + "\n")
            out.flush()
    print(summary(rows), flush=True)


if __name__ == "__main__":
    main()
