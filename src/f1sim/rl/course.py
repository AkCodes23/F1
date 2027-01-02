"""The whole course of training, unattended: every algorithm and seed goes through the stages, each on the driver of the last one.

    python -m f1sim.rl.course                                      everything, one run at a time
    python -m f1sim.rl.course --algos ppo --seeds 0 --stages drive   a part of it
    python -m f1sim.rl.course --trial                              first of all: is it better to look further ahead (--gamma)?
    python -m f1sim.rl.course --keep-in /shared/runs --only drive_ppo_s1   one of many computers; start it again anywhere after a cut
    python -m f1sim.rl.course --list                               what is done and what is left

Start it again at any time, after a crash, a restart of the computer or Ctrl+C: finished runs are left alone, and one that was
cut short goes on from its last exam. All algorithms finish a stage before the next one begins, so stopping early still leaves a
fair comparison. A run whose stage before is missing or failed is left out, and the others go on. One whose learner broke (health.py)
is a failed seed and is not tried again. When SAME_FAULT runs end for the same reason, everything stops: it will not be the last.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from f1sim.race.cockpit import SEEN

from . import keep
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
# Drivers knew their 12 circuits by heart and went off elsewhere. Every second car in the mirror helps against it.
MIRRORED = ("--mirror",)
READY = True    # the car is frozen since 0.2.22; False stops the course, as another car would mean starting again
TRIES = 2       # of one run, before the course goes on without it
SAME_FAULT = 2
TRIAL_ALGOS, TRIAL_EVALUATIONS = ("fasttd3", "flashsac"), 5
TRIAL = {"trial_near": 0.99, "trial_far": BUNDLE_GAMMA}     # what a reward one step later counts, for each arm

# Every run has as many steps of all cars together, so a slow machine gives the same driver as a quick one. About 6 hours for every
# algorithm at its speed on 4 processors with matrix units, 12 circuits, 2027-01-01 (speed --course); a trial run has the share of its minutes.
STEPS = {"ppo": 240_000_000, "apprentice": 220_000_000, "fasttd3": 78_000_000, "flashsac": 80_000_000, "sac": 82_000_000, "tqc": 76_000_000, "crossq": 112_000_000}
TRIAL_SHARE = TUNING_MINUTES / FINAL_MINUTES
# Without them, a learner on processors gives every large block of memory back and asks for it again: a third of its time.
MEMORY_HABITS = {"MALLOC_MMAP_THRESHOLD_": "4000000000", "MALLOC_TRIM_THRESHOLD_": "8000000000", "MALLOC_TOP_PAD_": "500000000", "NUMBA_NUM_THREADS": "1"}


@dataclass(frozen=True)
class Stage:
    name: str
    own: tuple[str, ...]


FULL_GRIDS = ("--full-grids", "Monza", "Budapest")   # 2 of 12 circuits: a long run to the first corner, and a narrow road
OLDER = ("--extras", *sorted(SEEN), "past")      # half of the rivals are older versions of the learner
RACE_SKILLS = ("attack", "side by side", "defend")
DAY_SKILLS = (*RACE_SKILLS, "meeting a joiner", "stopped car", "being lapped", "slow zone", "rejoining", "team order", "broken wing")
# What the Apprentice learned from its teacher goes on counting for a while, or it forgets half of its circuits (apprentice.py) [E].
# At the usual price of a crash it learned to win more by speed than it lost by going off; four times as much turned that round (27 million steps, one seed).
OF_ALGO = {"apprentice": ("--keep-lessons", "1", "--crash-price", "4")}
# These three drove too close to the edge: on six circuits they had never seen 13% of TQC's cars were off within a minute, and 5% after 8 million
# further steps at six times the price (one seed). In the first stage the price rises while they learn.
# PPO still lost 9 to 15% of its cars on circuits it knew; it gets the price that helped the Apprentice, which learns in the same way.
DEAR = {"sac": 6, "tqc": 6, "crossq": 6, "ppo": 4}
# The first stage has a few races as well: racing pays nothing yet, but nobody meets other cars for the first time later.
# --grow: 0 is driving alone and 0.45 is where the racing of stages.py has fully grown.
STAGES = (Stage("drive", ("--grow", "0", "0", "--mix", "race", "--company", "0.2")),
          Stage("race", ("--grow", "0.15", "1", "--mix", "race", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *RACE_SKILLS)),
          Stage("day", ("--grow", "0.45", "1", "--mix", "day", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *DAY_SKILLS)),
          Stage("craft", ("--grow", "0.45", "1", "--mix", "craft", *OLDER, *FULL_GRIDS, "--most-contacts", "0.2", "--skills", *DAY_SKILLS)))


def name_of(stage: str, algo: str, seed: int) -> str:
    """As judge.py looks for them."""
    return f"{stage}_{algo}" + (f"_s{seed}" if seed else "")


def arguments(k: int, algo: str, seed: int, more: list[str], runs: Path = RUNS, by_clock: bool = False) -> list[str] | None:
    """For train.py; None if there is nothing to build on."""
    name = name_of(STAGES[k].name, algo, seed)
    if learner_file(runs / name, "latest").exists():
        return ["--resume", name]
    given = ["--algo", algo, "--seed", str(seed), "--name", name, "--stage", "final", "--evaluations", str(FINAL_EVALUATIONS),
             *SAME, *MIRRORED, *STAGES[k].own, *OF_ALGO.get(algo, ()),
             *((("--crash-price" if k else "--last-crash-price"), str(DEAR[algo])) if algo in DEAR else ()), *(() if by_clock else ("--steps", str(STEPS[algo]))), *more]
    if k == 0:
        return given
    before = runs / name_of(STAGES[k - 1].name, algo, seed)
    return [*given, "--start-from", str(before / "best.zip")] if is_finished(before) else None


def trial_arguments(arm: str, algo: str, seed: int, by_clock: bool = False, runs: Path = RUNS) -> list[str]:
    name = name_of(arm, algo, seed)
    if learner_file(runs / name, "latest").exists():
        return ["--resume", name]
    return ["--algo", algo, "--seed", str(seed), "--name", name, "--minutes", str(TUNING_MINUTES), "--evaluations", str(TRIAL_EVALUATIONS),
            *SAME, *STAGES[0].own, "--gamma", str(TRIAL[arm]), *(() if by_clock else ("--steps", str(round(TRIAL_SHARE * STEPS[algo]))))]


def why_ended(name: str, runs: Path = RUNS) -> str:
    """The reason a run gave, or the last line of its log, as a crash of Python leaves it."""
    log = Path("out") / f"{name}.log"
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()] if log.exists() else []
    return why_broken(runs / name) or (lines[-1] if lines else "no reason given")


def run(name: str, make, runs: Path = RUNS, call=subprocess.call, keep_in: Path | None = None) -> bool:
    """Train until the run is finished, at most TRIES times. `make()` gives the arguments, anew after every try."""
    for _ in range(TRIES):
        if reason := why_broken(runs / name):
            print(f"{name}: failed for good, {reason}", flush=True)
            return False
        if keep_in:
            try:
                keep.take(name, runs, keep_in, keep.myself(runs))
            except keep.Taken as somebody:
                print(f"{name}: left to another computer, {somebody}", flush=True)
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
            call([sys.executable, "-m", "f1sim.rl.train", *given, *(("--keep-in", str(keep_in)) if keep_in else ())], env=MEMORY_HABITS | os.environ, stdout=log, stderr=subprocess.STDOUT)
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
    parser.add_argument("--by-clock", action="store_true", help=f"{FINAL_MINUTES} minutes for every run instead of its number of steps, for one computer with a graphics card")
    parser.add_argument("--keep-in", type=Path, metavar="FOLDER", help="a shared folder that holds all runs (keep.py): every computer starts from there and goes on with what another one left")
    parser.add_argument("--only", nargs="+", metavar="RUN", help="these runs of it, as --list names them, to share the work among computers")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    more = ["--gamma", str(args.gamma)] if args.gamma else []
    if args.trial:
        jobs = {name_of(arm, algo, seed): partial(trial_arguments, arm, algo, seed, args.by_clock) for seed in args.seeds for algo in TRIAL_ALGOS for arm in TRIAL}
    else:
        jobs = {name_of(stage, algo, seed): partial(arguments, known.index(stage), algo, seed, more, RUNS, args.by_clock)
                for stage in known if stage in args.stages for seed in args.seeds for algo in args.algos}
    if args.only:
        if unknown := set(args.only) - set(jobs):
            parser.error(f"no run called {', '.join(sorted(unknown))}")
        jobs = {name: jobs[name] for name in args.only}
    if args.keep_in:        # what others have finished, and what the runs here build on
        before = [name_of(STAGES[known.index(stage) - 1].name, algo, seed) for stage in args.stages if known.index(stage) for seed in args.seeds for algo in args.algos]
        for name in {*jobs, *(() if args.trial else before)}:
            if keep.note_of(name, args.keep_in).get("finished") and not is_finished(RUNS / name):
                keep.take(name, RUNS, args.keep_in, None)
    left = {name: make for name, make in jobs.items() if not is_finished(RUNS / name)}
    print(f"{len(jobs) - len(left)} of {len(jobs)} runs are finished; {len(left)} left", flush=True)
    if args.list:
        print("\n".join(left))
        return
    if not READY:
        raise SystemExit("the car is not final, so the course does not start; see READY in course.py")
    failed, reasons = [], Counter()
    for name, make in left.items():
        if run(name, make, keep_in=args.keep_in):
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
