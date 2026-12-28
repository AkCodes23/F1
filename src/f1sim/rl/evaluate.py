"""Measure a driver: lap times from a standing start, and how often it leaves the track."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.car.params import CARS
from f1sim.track.road import circuits, reference_lap

from .episodes import Episodes

TIME_LIMIT_S = 400.0
SELECTION_CARS, SELECTION_SEED = 48, 123  # used during training to pick the best version
REPORT_CARS, REPORT_SEED = 240, 2026     # fresh starts for reported figures, so selection cannot flatter them
# Among others: contacts in 128 starts vary from 0 to 0.21 for the very same driver. More cars cost little, as they share a simulation.
RACE_SELECTION_STARTS, RACE_REPORT_STARTS = 384, 2000


def _zero_schedule(_progress_remaining: float) -> float:
    return 0.0


# Inference-only load: bypass training schedule closures that may capture PosixPath on Linux runs.
_INFERENCE_CUSTOM_OBJECTS = {
    "learning_rate": 0.0,
    "lr_schedule": _zero_schedule,
    "clip_range": _zero_schedule,
}


def load_policy(path: Path):
    """Returns act(observations) -> actions. The run's config.json says which algorithm wrote the file."""
    from .algorithms import model_class
    from .parallel import ParallelAgent

    path = Path(path)
    config = json.loads((path.parent / "config.json").read_text())
    cls = model_class(config["algo"])
    if isinstance(cls, type) and issubclass(cls, ParallelAgent):
        model = cls.load(path, device="cpu")
    else:
        model = cls.load(path, device="cpu", custom_objects=_INFERENCE_CUSTOM_OBJECTS)
    act = lambda obs: model.predict(obs, deterministic=True)[0]
    act.model = model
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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Time a trained driver on one or more circuits.")
    parser.add_argument("model", type=Path, help="e.g. runs/all_ppo/best.zip")
    parser.add_argument("--tracks", nargs="*", metavar="TRACK")
    parser.add_argument("--starts", type=int, default=RACE_REPORT_STARTS, help="of a driver trained in races: over all circuits together")
    parser.add_argument("--seed", type=int, default=REPORT_SEED, help="of those starts")
    parser.add_argument("--drills", action="store_true", help="of a driver trained in races: single moments, beside the rule driver (drills.py)")
    parser.add_argument("--processes", type=int, default=4, help="with --drills: so many share the circuits")
    args = parser.parse_args(argv)
    config_path = args.model.parent / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    car = config.get("car", "f1")
    known = list(circuits(CARS[car]))
    if args.tracks:
        bad = [t for t in args.tracks if t not in known]
        if bad:
            parser.error(f"car {car!r} has no circuit(s): {', '.join(bad)}")
        tracks = args.tracks
    else:
        tracks = config.get("tracks") or known
    act = load_policy(args.model)
    if args.drills:
        if not act.racing:
            parser.error("--drills are for a driver trained in races")
        from .drills import side_by_side, table

        print(table(*side_by_side(tracks, args.model, args.processes, car=car, seed=args.seed, extras=act.extras)))
        return
    if act.racing:
        from .exam import RaceExam

        exam = RaceExam(tracks, car=car, seed=args.seed, cars=args.starts, extras=act.extras)
        result = exam.measure(act)
        print(f"car: {car}  racing: True  starts: {result['starts']}  crash rate: {result['crash_rate']:.1%}  "
              f"passes/car/min: {result['passes']:.3f}  contacts/car/min: {result['contacts']:.3f}")
        print(f"{'circuit':13}{'flying lap':>11}{'real pole':>11}{'ratio':>7}")
        for row in result["laps"]:
            pole, lap = row["reference_s"], row["flying_s"]
            shown = f"{lap:10.2f}s{pole:10.2f}s{lap / pole:7.2f}" if lap else f"{'off track at ' + format(row['distance_laps'], '.2f') + ' laps':>29}"
            some = "" if row["clean"] or not lap else f"   only {row['clean_share']:.0%} of the cars got round"
            print(f"{row['track']:13}{shown}{some}")
        return
    print(f"car: {car}")
    print(f"{'circuit':13}{'flying lap':>11}{'real pole':>11}{'ratio':>7}{'off-track rate':>16}")
    for row in timed_laps(act, tracks, car=car):
        pole, lap = reference_lap(row["track"], CARS[car]), row["flying_s"]
        shown = f"{lap:10.2f}s{pole:10.2f}s{lap / pole:7.2f}" if lap else f"{'off track at ' + format(row['distance_laps'], '.2f') + ' laps':>29}"
        print(f"{row['track']:13}{shown}{crash_rate(act, [row['track']], car=car, cars=REPORT_CARS, seed=REPORT_SEED):15.0%}")


if __name__ == "__main__":
    main()
