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
from f1sim.race.cockpit import SEEN, known
from f1sim.track.road import circuits, reference_lap

from .algorithms import ALGORITHMS, VARIANTS, build
from .env import F1VecEnv
from .evaluate import crash_rate, timed_laps
from .store import keep_model, write_manifest

FINAL_RATE_SHARE = 0.05
CONTACT_SCORE = 0.1        # a contact for each car and minute is worth 10% of the lap time
FOREVER = 10**12
TUNING_MINUTES, FINAL_MINUTES = 15, 40
STAGES = {"tuning": TUNING_MINUTES, "final": FINAL_MINUTES}


class Budget:
    """Evaluates at a fixed time interval and stops when the time is used up."""

    def __init__(self, folder: Path, tracks: list[str], car: str, minutes: float, evaluations: int, exam=None,
                 step_marks: tuple[int, ...] = (100_000, 250_000, 500_000)):
        """`exam.measure_file(path)` gives laps and crash rate of a saved model; by default those of a car alone, see evaluate.py."""
        if not 0 < minutes <= FINAL_MINUTES:
            raise ValueError(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
        self.folder, self.tracks, self.car, self.exam = folder, tracks, car, exam
        self.budget, self.interval = minutes * 60, minutes * 60 / evaluations
        self.trained, self.next_at, self.best = 0.0, 0.0, -np.inf  # seconds, evaluation time excluded
        self._marks_left = sorted(step_marks)
        self.latest_row = self.best_row = None
        self._tick, self._told = None, 0.0
        self.on_progress = None  # called with the share of the time that is used up, after every hundredth
        self.on_best = None     # called with the file of each new best version

    def describe(self, finished: bool) -> None:
        """Bring manifest.json up to date."""
        config = json.loads((self.folder / "config.json").read_text())
        write_manifest(self.folder, finished=finished, algorithm=config["algo"], variant=config["variant"],
                       stage=config["stage"], car=self.car, tracks=self.tracks, latest=self.latest_row, best=self.best_row)

    @property
    def progress(self) -> float:
        return min(1.0, self.trained / self.budget)

    def __getstate__(self) -> dict:
        """What goes into a saved model with its learning-rate schedule: the clock, not the running environment."""
        return self.__dict__ | {"exam": None, "on_progress": None, "on_best": None}

    def decayed(self, rate: float):
        """Learning rate falling linearly over the time budget; steadies a driver that is on the limit."""
        return lambda _progress: rate * max(FINAL_RATE_SHARE, 1 - self.progress)

    def __call__(self, model, steps: int) -> bool:
        """Call after every simulation step. False once the time is used up."""
        now = time.perf_counter()
        self.trained += now - (self._tick or now)
        hit_time = self.trained >= self.next_at
        hit_mark = bool(self._marks_left and steps >= self._marks_left[0])
        if hit_time or hit_mark:
            if hit_time:
                self.next_at += self.interval
            while self._marks_left and steps >= self._marks_left[0]:
                self._marks_left.pop(0)
            self._evaluate(model, steps)
        if self.on_progress and self.progress >= self._told + 0.01:
            self._told = self.progress
            self.on_progress(self.progress)
        self._tick = time.perf_counter()
        return self.trained < self.budget

    def _alone(self, act) -> dict:
        laps = [lap | {"reference_s": reference_lap(lap["track"], CARS[self.car])}
                for lap in timed_laps(act, self.tracks, self.car)]
        return {"crash_rate": crash_rate(act, self.tracks, car=self.car), "laps": laps}

    def _evaluate(self, model, steps: int) -> None:
        keep_model(model, self.folder, "latest")
        act = lambda obs: model.predict(obs, deterministic=True)[0]
        found = self.exam.measure_file(self.folder / "latest.zip") if self.exam else self._alone(act)
        laps = found["laps"]
        row = {"minutes": round(self.trained / 60, 2), "steps": steps,
               "updates": getattr(model, "_n_updates", None) or getattr(model, "updates", 0),
               **found}
        with open(self.folder / "progress.jsonl", "a") as log:
            log.write(json.dumps(row) + "\n")
        pace, score = _pace(laps), score_of(row)
        if score > self.best:
            self.best, self.best_row = score, row
            keep_model(model, self.folder, "best")
            if self.on_best:
                self.on_best(self.folder / "best.zip")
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
    """Higher is better: clean circuits first, then reliability, then pace. Picks versions and variants alike.
    In races, running into others counts too."""
    return -_pace(row["laps"]) - row["crash_rate"] - CONTACT_SCORE * row.get("contacts", 0.0)


class _BudgetCallback(BaseCallback):
    """Lets Stable-Baselines3 consult the budget."""

    def __init__(self, budget: Budget):
        super().__init__()
        self.budget = budget

    def _on_step(self) -> bool:
        return self.budget(self.model, self.num_timesteps)


def _callbacks(budget: Budget, upgraded: bool):
    if not upgraded:
        return _BudgetCallback(budget)
    from stable_baselines3.common.callbacks import CallbackList
    from .upgrades import TrackInputs
    both = CallbackList([TrackInputs(), _BudgetCallback(budget)])
    both.budget = budget  # what the Apprentice's lessons consult
    return both


def parse(arguments=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a driver.")
    parser.add_argument("--algo", choices=list(ALGORITHMS), default="ppo")
    parser.add_argument("--tracks", nargs="+", default=["Spielberg"], choices=list(circuits(CARS["f1"])), metavar="TRACK")
    parser.add_argument("--car", choices=list(CARS), default="f1")
    parser.add_argument("--racing", action="store_true", help="small races on the car of the real races (racing.py)")
    parser.add_argument("--extras", nargs="*", default=[], choices=[*SEEN, "past"],
                        help="with --racing: rain and wind, battery and brake balance, flags, older versions as rivals")
    parser.add_argument("--minutes", type=float, help=f"for trying things out; at most and by default {FINAL_MINUTES}")
    parser.add_argument("--stage", choices=list(STAGES), help="a part of the comparison; fixes the minutes")
    parser.add_argument("--variant", default="default", help="settings to use, see VARIANTS in algorithms.py")
    parser.add_argument("--evaluations", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cars", type=int, help="for trying things out: cars simulated together")
    parser.add_argument("--processes", type=int, default=4, help="with --racing: so many share the circuits")
    parser.add_argument("--decay", action="store_true", help="shrink the learning rate over the budget")
    parser.add_argument("--randomise", action="store_true", help="randomise grip, drag and fuel per episode for generalisation")
    parser.add_argument("--race-focus", action="store_true", help="encourage wheel-to-wheel racing rewards and tighter starts (racing.py)")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="default: the GPU where it helps and is available")
    parser.add_argument("--upgraded", action="store_true", help="the learner upgrades of upgrades.py (after the 2026-12-20 round)")
    parser.add_argument("--name", help="run folder name")
    args = parser.parse_args(arguments)
    if args.stage and args.minutes is not None:
        parser.error(f"the {args.stage} stage always takes {STAGES[args.stage]} minutes")
    if args.stage and args.cars is not None:
        parser.error("the number of cars in a stage is that of the algorithm")
    args.minutes = STAGES[args.stage or "final"] if args.minutes is None else args.minutes
    if not 0 < args.minutes <= FINAL_MINUTES:
        parser.error(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
    if args.variant not in VARIANTS[args.algo]:
        parser.error(f"{args.algo} has these variants: {', '.join(VARIANTS[args.algo])}")
    if args.extras and not args.racing:
        parser.error("--extras belong to --racing")
    if args.race_focus and not args.racing:
        parser.error("--race-focus belongs to --racing")
    args.decay = args.decay or bool(args.stage)
    return args


def main() -> None:
    args = parse()
    name = args.name or f"{args.algo}_{args.tracks[0]}_{args.seed}"
    folder = Path("runs") / name
    if folder.exists():
        raise SystemExit(f"{folder} already exists; choose another --name")
    cars, wants_gpu = ALGORITHMS[args.algo]
    cars = args.cars or cars
    args.device = args.device or ("cuda" if wants_gpu and torch.cuda.is_available() else "cpu")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(vars(args), indent=2))

    torch.set_num_threads(args.threads)
    if args.racing:
        from .split import SplitRacingVecEnv
        extras = known(set(args.extras) - {"past"})
        env = exam = SplitRacingVecEnv(args.tracks, cars, args.car, args.seed, args.processes, extras=extras,
                                       randomise=args.randomise, **({"race_focus": True} if args.race_focus else {}))
    else:
        env, exam = F1VecEnv(args.tracks, cars, args.car, args.seed, randomise=args.randomise), None
    budget = Budget(folder, args.tracks, args.car, args.minutes, args.evaluations, exam)
    if args.racing:
        env.grow(0.0)
        budget.on_progress = env.grow
    if "past" in args.extras:
        budget.on_best = env.remember
    model = build(args.algo, env, args.seed, budget.decayed if args.decay else float, args.device, args.variant, args.upgraded)
    if hasattr(model, "explore"):
        from .parallel import train as train_parallel
        train_parallel(model, env, budget)
    else:
        model.learn(FOREVER, callback=_callbacks(budget, args.upgraded))
    keep_model(model, folder, "latest")
    budget.describe(finished=True)
    env.close()


if __name__ == "__main__":
    main()
