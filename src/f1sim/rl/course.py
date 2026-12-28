"""The whole course of training, unattended: every algorithm and seed goes through the stages, each on the driver of the last one.

    python -m f1sim.rl.course                                      everything, one run at a time
    python -m f1sim.rl.course --algos ppo --seeds 0 --stages drive   a part of it
    python -m f1sim.rl.course --list                               what is done and what is left

Start it again at any time, after a crash, a restart of the computer or Ctrl+C: finished runs are left alone, and one that was
cut short goes on from its last exam. All algorithms finish a stage before the next one begins, so stopping early still leaves a
fair comparison. A run whose stage before is missing or failed is left out, and the others go on.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from f1sim.race.cockpit import SEEN

from .resume import learner_file
from .store import is_finished
from .train import FINAL_MINUTES
from .tune import FINAL_EVALUATIONS, RACING_MANY_CIRCUITS

RUNS = Path("runs")
ALGOS, SEEDS = ("apprentice", "fasttd3", "flashsac", "ppo"), (0, 1, 2)
# What a driver sees and does must stay the same through all stages, so the first one has all of it already.
SAME = ("--racing", "--upgraded", "--randomise", "--car", "f1-2025-calibrated", "--extras", *sorted(SEEN), "--tracks", *RACING_MANY_CIRCUITS)
READY = False   # drivers do not see their tyres, brakes, dirty air or DRS yet, and with other inputs all would have to start again
TRIES = 2       # of one run, before the course goes on without it


@dataclass(frozen=True)
class Stage:
    name: str
    own: tuple[str, ...]


# --grow: 0 is driving alone and 0.45 is where the racing of stages.py has fully grown.
STAGES = (Stage("drive", ("--grow", "0", "0")),
          Stage("race", ("--grow", "0.15", "1", "--most-contacts", "0.2")))


def name_of(stage: str, algo: str, seed: int) -> str:
    """As judge.py looks for them."""
    return f"{stage}_{algo}" + (f"_s{seed}" if seed else "")


def arguments(k: int, algo: str, seed: int, more: list[str], runs: Path = RUNS) -> list[str] | None:
    """For train.py; None if there is nothing to build on."""
    name = name_of(STAGES[k].name, algo, seed)
    if learner_file(runs / name, "latest").exists():
        return ["--resume", name]
    given = ["--algo", algo, "--seed", str(seed), "--name", name, "--stage", "final", "--evaluations", str(FINAL_EVALUATIONS),
             *SAME, *STAGES[k].own, *more]
    if k == 0:
        return given
    before = runs / name_of(STAGES[k - 1].name, algo, seed)
    return [*given, "--start-from", str(before / "best.zip")] if is_finished(before) else None


def run(name: str, make, runs: Path = RUNS, call=subprocess.call) -> bool:
    """Train until the run is finished, at most TRIES times. `make()` gives the arguments, anew after every try."""
    for _ in range(TRIES):
        given = make()
        if given is None:
            print(f"{name}: left out, the stage before is not finished", flush=True)
            return False
        folder = runs / name
        if folder.exists() and "--resume" not in given:
            print(f"{name}: left out, its folder has nothing to go on from; remove it to start again", flush=True)
            return False
        print(f"{name}: {'goes on' if '--resume' in given else 'starts'}", flush=True)
        Path("out").mkdir(exist_ok=True)
        with open(Path("out") / f"{name}.log", "a") as log:
            call([sys.executable, "-m", "f1sim.rl.train", *given], stdout=log, stderr=subprocess.STDOUT)
        if is_finished(folder):
            print(f"{name}: finished", flush=True)
            return True
    print(f"{name}: did not finish, see out/{name}.log", flush=True)
    return False


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = [stage.name for stage in STAGES]
    parser.add_argument("--stages", nargs="+", choices=known, default=known)
    parser.add_argument("--algos", nargs="+", choices=ALGOS, default=list(ALGOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--bundle", action="store_true", help="give it to every run, once a trial has shown that it helps (train.py)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    more = ["--bundle"] if args.bundle else []
    todo = [(known.index(stage), algo, seed) for stage in known if stage in args.stages for seed in args.seeds for algo in args.algos]
    left = [job for job in todo if not is_finished(RUNS / name_of(known[job[0]], *job[1:]))]
    print(f"{len(todo) - len(left)} of {len(todo)} runs are finished; {len(left)} left, {len(left) * FINAL_MINUTES / 60:.0f} h of training plus the exams", flush=True)
    if args.list:
        print("\n".join(name_of(known[k], algo, seed) for k, algo, seed in left))
        return
    if not READY:
        raise SystemExit("the inputs of the drivers are not final, so the course does not start; see READY in course.py")
    failed = [name for k, algo, seed in left if not run(name := name_of(known[k], algo, seed), lambda: arguments(k, algo, seed, more))]
    if failed:
        raise SystemExit(f"not finished: {', '.join(failed)}")


if __name__ == "__main__":
    main()
