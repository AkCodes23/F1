"""Measure a driver: lap times from a standing start, and how often it leaves the track."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.car.params import CARS
from f1sim.track.road import circuits, reference_lap

from .env import Episodes

TIME_LIMIT_S = 400.0
SELECTION_CARS, SELECTION_SEED = 48, 123  # used during training to pick the best version
REPORT_CARS, REPORT_SEED = 240, 2026     # fresh starts for reported figures, so selection cannot flatter them


def load_policy(path: Path):
    """Returns act(observations) -> actions. The run's config.json says which algorithm wrote the file."""
    from .algorithms import model_class

    path = Path(path)
    config = json.loads((path.parent / "config.json").read_text())
    model = model_class(config["algo"]).load(path, device="cpu")
    act = lambda obs: model.predict(obs, deterministic=True)[0]
    act.racing = config.get("racing", False)  # trained among other cars: it wants what race/sights.py shows
    act.extras = tuple(name for name in config.get("extras", ()) if name != "past")
    return act


def timed_laps(act, tracks: list[str], car="f1") -> list[dict]:
    """One car per circuit drives a standing lap and then a flying lap."""
    sim = BatchSim(tracks, len(tracks), car)
    standing = np.full(len(tracks), np.nan)
    while True:
        running = ~sim.off & (sim.laps < 2) & (sim.t < TIME_LIMIT_S)
        if not running.any():
            break
        sim.step(act(sim.observe()))
        standing = np.where((sim.laps == 1) & np.isnan(standing), sim.last_lap, standing)
        # Freeze cars that are finished so a later crash cannot change their result.
        for c in np.flatnonzero((sim.laps >= 2) & ~sim.off):
            sim.off[c] = True
    return [{"track": name, "clean": bool(sim.laps[i] >= 2),
             "standing_s": _number(standing[i]),
             "flying_s": _number(sim.last_lap[i]) if sim.laps[i] >= 2 else None,
             "distance_laps": float(sim.travelled[i] / sim.tracks[i].length)} for i, name in enumerate(tracks)]


def crash_rate(act, tracks: list[str], seconds: float = 60.0, car="f1", cars: int = SELECTION_CARS,
               seed: int = SELECTION_SEED) -> float:
    """Share of random mid-lap starts that leave the track (or stall) within `seconds`."""
    steps = int(seconds * 20)
    runs = Episodes(tracks, cars, car, steps + 1, np.random.default_rng(seed))
    for c in range(cars):
        runs.spawn(c)
    failed = np.zeros(cars, dtype=bool)
    for _ in range(steps):
        failed |= runs.step(act(runs.sim.observe()))[1]
    return float(failed.mean())


def _number(value) -> float | None:
    return None if np.isnan(value) else float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Time a trained driver on one or more circuits.")
    parser.add_argument("model", type=Path, help="e.g. runs/all_ppo/best.zip")
    parser.add_argument("--tracks", nargs="*", default=list(circuits(CARS["f1"])), choices=list(circuits(CARS["f1"])), metavar="TRACK")
    args = parser.parse_args()
    act = load_policy(args.model)
    print(f"{'circuit':13}{'flying lap':>11}{'real pole':>11}{'ratio':>7}{'off-track rate':>16}")
    for row in timed_laps(act, args.tracks):
        pole, lap = reference_lap(row["track"], CARS["f1"]), row["flying_s"]
        shown = f"{lap:10.2f}s{pole:10.2f}s{lap / pole:7.2f}" if lap else f"{'off track at ' + format(row['distance_laps'], '.2f') + ' laps':>29}"
        print(f"{row['track']:13}{shown}{crash_rate(act, [row['track']], cars=REPORT_CARS, seed=REPORT_SEED):15.0%}")


if __name__ == "__main__":
    main()
