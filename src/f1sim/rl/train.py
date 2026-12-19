"""Train a driver for a fixed wall-clock budget, so algorithms can be compared fairly.

Every algorithm gets the same two stages: TUNING_MINUTES for each of its variants, then FINAL_MINUTES with the
best one (see tune.py). No run can be given more than FINAL_MINUTES.

Writes to runs/<name>/ what store.py describes: latest.zip and best.zip, updated in place, and the results.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from f1sim.car.params import CARS
from f1sim.track.road import circuits, reference_lap

from .algorithms import ALGORITHMS, VARIANTS, build
from .env import F1VecEnv
from .evaluate import crash_rate, timed_laps
from .store import keep_model, write_manifest

FINAL_RATE_SHARE = 0.05
FOREVER = 10**12
TUNING_MINUTES, FINAL_MINUTES = 15, 40
STAGES = {"tuning": TUNING_MINUTES, "final": FINAL_MINUTES}


class Budget:
    """Evaluates at a fixed time interval and stops when the time is used up."""

    def __init__(self, folder: Path, tracks: list[str], car: str, minutes: float, evaluations: int):
        if not 0 < minutes <= FINAL_MINUTES:
            raise ValueError(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
        self.folder, self.tracks, self.car = folder, tracks, car
        self.budget, self.interval = minutes * 60, minutes * 60 / evaluations
        self.trained, self.next_at, self.best = 0.0, 0.0, -np.inf  # seconds, evaluation time excluded
        self.latest_row = self.best_row = None
        self._tick = None

    def describe(self, finished: bool) -> None:
        """Bring manifest.json up to date."""
        config = json.loads((self.folder / "config.json").read_text())
        write_manifest(self.folder, finished=finished, algorithm=config["algo"], variant=config["variant"],
                       stage=config["stage"], car=self.car, tracks=self.tracks, latest=self.latest_row, best=self.best_row)

    @property
    def progress(self) -> float:
        return min(1.0, self.trained / self.budget)

    def decayed(self, rate: float):
        """Learning rate falling linearly over the time budget; steadies a driver that is on the limit."""
        return lambda _progress: rate * max(FINAL_RATE_SHARE, 1 - self.progress)

    def __call__(self, model, steps: int) -> bool:
        """Call after every simulation step. False once the time is used up."""
        now = time.perf_counter()
        self.trained += now - (self._tick or now)
        if self.trained >= self.next_at:
            self._evaluate(model, steps)
            self.next_at += self.interval
        self._tick = time.perf_counter()
        return self.trained < self.budget

    def _evaluate(self, model, steps: int) -> None:
        act = lambda obs: model.predict(obs, deterministic=True)[0]
        laps = [lap | {"reference_s": reference_lap(lap["track"], CARS[self.car])}
                for lap in timed_laps(act, self.tracks, self.car)]
        row = {"minutes": round(self.trained / 60, 2), "steps": steps,
               "updates": getattr(model, "_n_updates", None) or getattr(model, "updates", 0),
               "crash_rate": crash_rate(act, self.tracks, car=self.car), "laps": laps}
        keep_model(model, self.folder, "latest")
        with open(self.folder / "progress.jsonl", "a") as log:
            log.write(json.dumps(row) + "\n")
        pace, score = _pace(laps), score_of(row)
        if score > self.best:
            self.best, self.best_row = score, row
            keep_model(model, self.folder, "best")
        self.latest_row = row
        self.describe(finished=False)
        clean = sum(lap["clean"] for lap in laps)
        print(f"{row['minutes']:6.1f} min {steps:>10,} steps  clean {clean}/{len(laps)}  "
              f"crash rate {row['crash_rate']:.0%}  pace {pace:.2f}x pole", flush=True)


def _simple_reference(track: str) -> float:
    """Runs from before the reference was written down all used the simple car."""
    return reference_lap(track, CARS["f1"])


def _pace(laps: list[dict]) -> float:
    """Flying laps relative to real pole laps; 3 for a circuit without a clean lap."""
    return float(np.mean([lap["flying_s"] / lap.get("reference_s", _simple_reference(lap["track"])) if lap["clean"] else 3.0 for lap in laps]))


def score_of(row: dict) -> float:
    """Higher is better: clean circuits first, then reliability, then pace. Picks versions and variants alike."""
    return -_pace(row["laps"]) - row["crash_rate"]


class _BudgetCallback(BaseCallback):
    """Lets Stable-Baselines3 consult the budget."""

    def __init__(self, budget: Budget):
        super().__init__()
        self.budget = budget

    def _on_step(self) -> bool:
        return self.budget(self.model, self.num_timesteps)


def parse(arguments=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a driver.")
    parser.add_argument("--algo", choices=list(ALGORITHMS), default="ppo")
    parser.add_argument("--tracks", nargs="+", default=["Spielberg"], choices=list(circuits(CARS["f1"])), metavar="TRACK")
    parser.add_argument("--car", choices=list(CARS), default="f1")
    parser.add_argument("--minutes", type=float, help=f"for trying things out; at most and by default {FINAL_MINUTES}")
    parser.add_argument("--stage", choices=list(STAGES), help="a part of the comparison; fixes the minutes")
    parser.add_argument("--variant", default="default", help="settings to use, see VARIANTS in algorithms.py")
    parser.add_argument("--evaluations", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--decay", action="store_true", help="shrink the learning rate over the budget")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="default: the GPU where it helps and is available")
    parser.add_argument("--name", help="run folder name")
    args = parser.parse_args(arguments)
    if args.stage and args.minutes is not None:
        parser.error(f"the {args.stage} stage always takes {STAGES[args.stage]} minutes")
    args.minutes = STAGES[args.stage or "final"] if args.minutes is None else args.minutes
    if not 0 < args.minutes <= FINAL_MINUTES:
        parser.error(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
    if args.variant not in VARIANTS[args.algo]:
        parser.error(f"{args.algo} has these variants: {', '.join(VARIANTS[args.algo])}")
    args.decay = args.decay or bool(args.stage)
    return args


def main() -> None:
    args = parse()
    name = args.name or f"{args.algo}_{args.tracks[0]}_{args.seed}"
    folder = Path("runs") / name
    if folder.exists():
        raise SystemExit(f"{folder} already exists; choose another --name")
    cars, wants_gpu = ALGORITHMS[args.algo]
    args.device = args.device or ("cuda" if wants_gpu and torch.cuda.is_available() else "cpu")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(vars(args), indent=2))

    torch.set_num_threads(args.threads)
    env = F1VecEnv(args.tracks, cars, args.car, args.seed)
    budget = Budget(folder, args.tracks, args.car, args.minutes, args.evaluations)
    model = build(args.algo, env, args.seed, budget.decayed if args.decay else float, args.device, args.variant)
    if hasattr(model, "explore"):
        from .parallel import train as train_parallel
        train_parallel(model, env, budget)
    else:
        model.learn(FOREVER, callback=_BudgetCallback(budget))
    keep_model(model, folder, "latest")
    budget.describe(finished=True)


if __name__ == "__main__":
    main()
