"""The whole course of training, unattended: every algorithm and seed goes through the stages, each on the driver of the last one.

    python -m f1sim.rl.course                                      everything, one run at a time
    python -m f1sim.rl.course --algos ppo --seeds 0 --stages drive   a part of it
    python -m f1sim.rl.course --trial                              first of all: is it better to look further ahead (--gamma)?
    python -m f1sim.rl.course --list                               what is done and what is left

Start it again at any time, after a crash, a restart of the computer or Ctrl+C: finished runs are left alone, and one that was
cut short goes on from its last exam. All algorithms finish a stage before the next one begins, so stopping early still leaves a
fair comparison. A run whose stage before is missing or failed is left out, and the others go on. One whose learner broke (health.py)
is a failed seed and is not tried again. When SAME_FAULT runs end for the same reason, everything stops: it will not be the last.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from f1sim.race.cockpit import SEEN

from .algorithms import ALGORITHMS
from .resume import learner_file
from .store import is_finished, read_manifest, why_broken
from .train import BUNDLE_GAMMA, FINAL_MINUTES, TUNING_MINUTES
from .tune import FINAL_EVALUATIONS, RACING_MANY_CIRCUITS
from .upgrades import LEAST_SPREAD

RUNS = Path("runs")
ALGOS, SEEDS = ("apprentice", "fasttd3", "flashsac", "ppo"), (0, 1, 2)
# What a driver sees and does must stay the same through all stages, so the first one has all of it already.
# The means of the latest versions and falling learning rates are for all of them: two algorithms fell apart late in the last round.
SAME = ("--racing", "--upgraded", "--randomise", "--steady", "--least-spread", str(LEAST_SPREAD), "--car", "f1-2025-calibrated", "--extras", *sorted(SEEN), "--tracks", *RACING_MANY_CIRCUITS)
READY = True    # the car is frozen since 0.2.22; False stops the course, as another car would mean starting again
TRIES = 2       # of one run, before the course goes on without it
SAME_FAULT = 2
TRIAL_ALGOS, TRIAL_EVALUATIONS = ("fasttd3", "flashsac"), 5
TRIAL = {"trial_near": 0.99, "trial_far": BUNDLE_GAMMA}     # what a reward one step later counts, for each arm

TRIAL_STEPS = {"fasttd3": 20_000_000, "flashsac": 12_000_000}   # about what the graphics card of the course does in the minutes of a trial run [E]


@dataclass(frozen=True)
class Stage:
    name: str
    own: tuple[str, ...]


FULL_GRIDS = ("--full-grids", "Monza", "Budapest")   # 2 of 12 circuits: a long run to the first corner, and a narrow road
OLDER = ("--extras", *sorted(SEEN), "past")      # half of the rivals are older versions of the learner
RACE_SKILLS = ("attack", "side by side", "defend")
DAY_SKILLS = (*RACE_SKILLS, "meeting a joiner", "stopped car", "being lapped", "slow zone", "rejoining", "team order", "broken wing")
# What the Apprentice learned from its teacher goes on counting for a while, or it forgets half of its circuits (apprentice.py) [E].
OF_ALGO = {"apprentice": ("--keep-lessons", "1")}
# The first stage has a few races as well: racing pays nothing yet, but nobody meets other cars for the first time later.
# --grow: 0 is driving alone and 0.45 is where the racing of stages.py has fully grown.
STAGES = (Stage("drive", ("--grow", "0", "0", "--mix", "race", "--company", "0.2")),
          Stage("race", ("--grow", "0.15", "1", "--mix", "race", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *RACE_SKILLS)),
          Stage("day", ("--grow", "0.45", "1", "--mix", "day", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *DAY_SKILLS)),
          Stage("craft", ("--grow", "0.45", "1", "--mix", "craft", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *DAY_SKILLS)))


def name_of(stage: str, algo: str, seed: int) -> str:
    """As judge.py looks for them."""
    return f"{stage}_{algo}" + (f"_s{seed}" if seed else "")


def arguments(k: int, algo: str, seed: int, more: list[str], runs: Path = RUNS) -> list[str] | None:
    """For train.py; None if there is nothing to build on."""
    name = name_of(STAGES[k].name, algo, seed)
    if learner_file(runs / name, "latest").exists():
        return ["--resume", name]
    given = ["--algo", algo, "--seed", str(seed), "--name", name, "--stage", "final", "--evaluations", str(FINAL_EVALUATIONS),
             *SAME, *STAGES[k].own, *OF_ALGO.get(algo, ()), *more]
    if k == 0:
        return given
    before = runs / name_of(STAGES[k - 1].name, algo, seed)
    return [*given, "--start-from", str(before / "best.zip")] if is_finished(before) else None


def trial_arguments(arm: str, algo: str, seed: int, by_steps: bool = False, runs: Path = RUNS) -> list[str]:
    name = name_of(arm, algo, seed)
    if learner_file(runs / name, "latest").exists():
        return ["--resume", name]
    return ["--algo", algo, "--seed", str(seed), "--name", name, "--minutes", str(TUNING_MINUTES), "--evaluations", str(TRIAL_EVALUATIONS),
            *SAME, *STAGES[0].own, "--gamma", str(TRIAL[arm]), *(("--steps", str(TRIAL_STEPS[algo])) if by_steps else ())]


def why_ended(name: str, runs: Path = RUNS) -> str:
    """The reason a run gave, or the last line of its log, as a crash of Python leaves it."""
    log = Path("out") / f"{name}.log"
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()] if log.exists() else []
    return why_broken(runs / name) or (lines[-1] if lines else "no reason given")


def run(name: str, make, runs: Path = RUNS, call=subprocess.call) -> bool:
    """Train until the run is finished, at most TRIES times. `make()` gives the arguments, anew after every try."""
    for _ in range(TRIES):
        if reason := why_broken(runs / name):
            print(f"{name}: failed for good, {reason}", flush=True)
            return False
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
            nothing = read_manifest(folder).get("learned") is False
            print(f"{name}: finished{', but it learned nothing: no version beats its start' if nothing else ''}", flush=True)
            return True
    print(f"{name}: did not finish, see out/{name}.log", flush=True)
    return False


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = [stage.name for stage in STAGES]
    parser.add_argument("--stages", nargs="+", choices=known, default=known)
    parser.add_argument("--algos", nargs="+", choices=list(ALGORITHMS), default=list(ALGOS), help="default: %(default)s; the others can go through it as well")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--gamma", type=float, help=f"give it to every run: {BUNDLE_GAMMA} once the trial has shown that it helps")
    parser.add_argument("--trial", action="store_true", help=f"{', '.join(TRIAL_ALGOS)} with each gamma, {TUNING_MINUTES} minutes a run, all of seed 0 first")
    parser.add_argument("--by-steps", action="store_true", help="with --trial: so many steps for every run instead of minutes, for other computers")
    parser.add_argument("--only", nargs="+", metavar="RUN", help="these runs of it, as --list names them, to share the work among computers")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    more = ["--gamma", str(args.gamma)] if args.gamma else []
    if args.by_steps and not args.trial:
        parser.error("--by-steps belongs to --trial")
    if args.trial:
        jobs = {name_of(arm, algo, seed): partial(trial_arguments, arm, algo, seed, args.by_steps) for seed in args.seeds for algo in TRIAL_ALGOS for arm in TRIAL}
    else:
        jobs = {name_of(stage, algo, seed): partial(arguments, known.index(stage), algo, seed, more)
                for stage in known if stage in args.stages for seed in args.seeds for algo in args.algos}
    if args.only:
        if unknown := set(args.only) - set(jobs):
            parser.error(f"no run called {', '.join(sorted(unknown))}")
        jobs = {name: jobs[name] for name in args.only}
    left = {name: make for name, make in jobs.items() if not is_finished(RUNS / name)}
    hours = len(left) * (TUNING_MINUTES if args.trial else FINAL_MINUTES) / 60
    print(f"{len(jobs) - len(left)} of {len(jobs)} runs are finished; {len(left)} left, {hours:.0f} h of training plus the exams", flush=True)
    if args.list:
        print("\n".join(left))
        return
    if not READY:
        raise SystemExit("the car is not final, so the course does not start; see READY in course.py")
    failed, reasons = [], Counter()
    for name, make in left.items():
        if run(name, make):
            continue
        failed.append(name)
        if make() is None:      # only left out, for want of the stage before
            continue
        reasons[reason := why_ended(name)] += 1
        if reasons[reason] >= SAME_FAULT:
            raise SystemExit(f"stopped: {SAME_FAULT} runs ended with \"{reason}\". Not finished: {', '.join(failed)} and what comes after them")
    if failed:
        raise SystemExit(f"not finished: {', '.join(failed)}")


if __name__ == "__main__":
    main()
