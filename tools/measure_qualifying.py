"""Drives whole qualifying sessions of the eight teams and compares them with those of 2025 (docs/TEAMS.md).

    python tools/measure_qualifying.py --tracks Monza Budapest --seeds 0 1 --out out/qualifying.json

A session of full length takes three to five minutes. Results are added to the file, so it can be stopped and started again.
REAL: means over the 23 dry sessions of 2025 of the sixteen cars of these teams (Sauber for Audi), from the times on formula1.com [M].
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from f1sim.race.full_race import full_race
from f1sim.race.points import QualifyingFormat
from f1sim.race.qualifying import QualifyingContest
from f1sim.race.realism import Realism
from f1sim.race.roster import driver_gaps, line_up
from f1sim.race.weekend import Qualifying

REAL = {"p8": 0.79, "p16": 1.75, "q1_p8": 0.64, "q1_p12": 0.87, "q1_p16": 1.48, "step12": -0.37, "step23": -0.18}
PACE, PACE_WORTH = 0.985, 0.26     # share of the grip of the fastest driver; % of a lap per % of it, driven on 23 circuits [M]


def contest(track: str, seed: int, share: float, teams: bool = True) -> dict:
    race = full_race(track, 16, 40, seed=seed, realism=Realism(form=True, blue_flags=True, team_cars=teams))
    session = Qualifying(range(16), QualifyingFormat(final_cars=8).scaled(share))
    pace = PACE - (driver_gaps(16) / 100 / PACE_WORTH if teams else 0.0) * np.ones(16)
    begun = time.time()
    q = QualifyingContest(race, session, pace=pace, seed=seed)
    q.run()
    return {"track": track, "seed": seed, "share": share, "wall": round(time.time() - begun), "out": np.flatnonzero(race.out).tolist(),
            "order": [int(c) for part in session.classification() for c in part],
            "runs": [[r.segment, int(r.car), round(r.seconds, 3), r.valid, round(r.gap_s, 1), r.tyres.laps] for r in q.runs]}


def figures(done: dict) -> tuple[dict, np.ndarray]:
    """Spreads and steps in % of a lap, and the best lap of each car put on the last segment by the median steps."""
    best = np.full((16, 3), np.nan)
    for segment, car, seconds, valid, *_ in done["runs"]:
        if valid:
            k = int(segment[-1]) - 1
            best[car, k] = np.nanmin([best[car, k], seconds])
    logs = 100 * np.log(best)
    steps = [float(np.nanmedian(logs[:, k + 1] - logs[:, k])) for k in (0, 1)]
    level = np.nanmin(logs + [sum(steps), steps[1], 0.0], axis=1)
    order, first = np.sort(level[np.isfinite(level)]), np.sort(logs[np.isfinite(logs[:, 0]), 0])
    at = lambda x, k: float(x[min(k, len(x)) - 1] - x[0])
    return {"p8": at(order, 8), "p16": at(order, 16), "q1_p8": at(first, 8), "q1_p12": at(first, 12), "q1_p16": at(first, 16),
            "step12": steps[0], "step23": steps[1]}, level - np.nanmin(level)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", nargs="+", default=["Monza", "Budapest"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--share", type=float, default=1.0, help="of the length of the segments")
    parser.add_argument("--same-cars", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("out/qualifying.json"))
    args = parser.parse_args()
    kept = json.loads(args.out.read_text()) if args.out.exists() else []
    for seed in args.seeds:
        for track in args.tracks:
            if not any((d["track"], d["seed"]) == (track, seed) for d in kept):
                kept.append(contest(track, seed, args.share, not args.same_cars))
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(kept))
            print(track, seed, {k: round(v, 2) for k, v in figures(kept[-1])[0].items()}, kept[-1]["wall"], "s", flush=True)
    show(kept)


def show(kept: list[dict]) -> None:
    rows = [figures(d) for d in kept]
    print("            simulated  real")
    for name, real in REAL.items():
        print(f"{name:10} {np.mean([f[name] for f, _ in rows]):9.2f} {real:6.2f}")
    levels = np.array([level for _, level in rows])
    print("deleted laps", np.mean([[not r[3] for r in d["runs"]].count(True) / len(d["runs"]) for d in kept]).round(3),
          "cars lost", sum(len(d["out"]) for d in kept), "in", len(kept))
    for c, row in enumerate(line_up(16)):
        print(f"{row['name']:8} {np.nanmean(levels[:, c]):5.2f}")


if __name__ == "__main__":
    main()
