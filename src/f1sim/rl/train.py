"""Train a driver for a fixed wall-clock budget, so algorithms can be compared fairly.

Every algorithm gets the same two stages: TUNING_MINUTES for each of its variants, then FINAL_MINUTES with the
best one (see tune.py). No run can be given more than FINAL_MINUTES.

Writes to runs/<name>/ what store.py describes: latest.zip and best.zip, updated in place, and the results.

A run that was cut short goes on with `--resume NAME`. A stage that builds on another one starts with
`--start-from runs/<name>/best.zip`, and `--grow 0.45 1` says which part of the way from driving alone to racing (stages.py) it covers.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from f1sim.car.params import CARS
from f1sim.race.cockpit import SEEN, known
from f1sim.track.road import circuits, reference_lap

from . import keep
from .algorithms import ALGORITHMS, FINAL_RATE_SHARE, GAMMA, VARIANTS, build, later_share
from .average import Average
from .env import F1VecEnv
from .evaluate import crash_rate, timed_laps
from .health import Broken, check, health
from .keep import MEMORY
from .memory import load_memory, save_memory
from .moments import MIXES
from .resume import keep_learner, learner_file, load_learner, read_learner
from .store import give_up, is_finished, keep_model, taken_over, why_broken, write_manifest
from .upgrades import LEAST_SPREAD

CONTACT_SCORE = 0.1        # a contact for each car and minute is worth 10% of the lap time
PASS_SCORE = 0.05          # a pass for each car and minute; half a contact, so that barging through never pays
MOST_PASSES = 1.0          # for each car and minute that count
SKILL_SCORE = 1.0          # with --most-contacts: one more drill in a hundred that is done is worth 1% of the lap time
TOO_ROUGH = 10.0           # more than any other mark can make good
AGAIN_SEED = 321           # starts for the second look at a version that seems to be the best
FIRST_BEST = 0.1           # with --steady: before this share of the time no version is the best, or a stage could pass on the driver it began with
EARLY_S = 60.0             # a stage that builds on another one is examined after this too: did the start of learning spoil the driver?
BUNDLE_GAMMA = 0.995       # with --bundle
FOREVER = 10**12
KEEP_S, MEMORY_S = 240.0, 900.0      # with --keep-in: seconds between two copies of the run, and of its replay memory
TUNING_MINUTES, FINAL_MINUTES = 15, 40
STAGES = {"tuning": TUNING_MINUTES, "final": FINAL_MINUTES}


class Budget:
    """Evaluates at a fixed time interval and stops when the time is used up."""

    KEPT = ("trained", "next_at", "best", "at_start", "latest_row", "best_row", "_marks_left", "_told", "early", "_from_step")

    def __init__(self, folder: Path, tracks: list[str], car: str, minutes: float, evaluations: int, exam=None,
                 step_marks: tuple[int, ...] | None = None, most_contacts: float | None = None, first_best: float = 0.0,
                 all_steps: int | None = None):
        """`exam.measure_file(path)` gives laps and crash rate of a saved model; by default those of a car alone, see evaluate.py.
        `step_marks`: also evaluates at these steps. By default only cars alone: in races they fall within the first seconds.
        `most_contacts`: see score_of. `first_best`: share of the time before which a version is examined but never the best.
        `all_steps`: the budget is so many steps of all cars together, whatever time they take; the minutes that are written down are then
        shares of it. For computers that differ, and to compare settings that must not profit from a quicker machine."""
        if not 0 < minutes <= FINAL_MINUTES:
            raise ValueError(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
        self.folder, self.tracks, self.car, self.exam = folder, tracks, car, exam
        self.budget, self.interval = minutes * 60, minutes * 60 / evaluations
        self.trained, self.next_at, self.best = 0.0, 0.0, -np.inf  # seconds, evaluation time excluded
        self._marks_left = sorted((() if exam else (100_000, 250_000, 500_000)) if step_marks is None else step_marks)
        self.first_best, self.at_start = first_best, None           # the second one: the score before anything was learned
        self.most_contacts, self.early = most_contacts, FOREVER     # `early`: seconds after which there is one more exam
        self.builds_on = False  # whether the driver comes from an earlier stage
        self.average = None     # an Average (average.py), if the mean of the latest versions is to be the driver
        self.latest_row = self.best_row = None
        self.all_steps, self._from_step = all_steps, None
        self._tick, self._told = None, 0.0
        self.keep = None        # called with the model, whether the run is finished and how far it is: keeps the run elsewhere
        self._kept_at = self._memory_at = time.monotonic()
        self.on_progress = None  # called with the share of the time that is used up, after every hundredth
        self.on_best = None     # called with the file of each new best version

    def describe(self, finished: bool) -> None:
        """Bring manifest.json up to date."""
        config = json.loads((self.folder / "config.json").read_text())
        write_manifest(self.folder, finished=finished, algorithm=config["algo"], variant=config["variant"],
                       stage=config["stage"], car=self.car, tracks=self.tracks, latest=self.latest_row, best=self.best_row,
                       taken_over=taken_over(self.folder), learned=None if self.at_start is None else bool(self.best > self.at_start))

    @property
    def progress(self) -> float:
        return min(1.0, self.trained / self.budget)

    def __getstate__(self) -> dict:
        """What goes into a saved model with its learning-rate schedule: the clock, not the running environment."""
        return self.__dict__ | {"exam": None, "on_progress": None, "on_best": None, "average": None, "keep": None}

    def state(self) -> dict:
        """Where the budget stands, for a run that goes on later."""
        return {name: getattr(self, name) for name in self.KEPT} | {"average": self.average and self.average.state()}

    def load(self, state: dict) -> None:
        for name in self.KEPT:
            setattr(self, name, state.get(name, getattr(self, name)))
        if self.average and state["average"]:
            self.average.load(state["average"])

    def decayed(self, rate: float):
        """Learning rate falling linearly over the time budget; steadies a driver that is on the limit."""
        return lambda _progress: rate * (later_share(self.progress) if self.builds_on else max(FINAL_RATE_SHARE, 1 - self.progress))

    def __call__(self, model, steps: int) -> bool:
        """Call after every simulation step. False once the time is used up."""
        now = time.perf_counter()
        if self.all_steps:
            self._from_step = steps if self._from_step is None else self._from_step
            self.trained = self.budget * (steps - self._from_step) / self.all_steps
        else:
            self.trained += now - (self._tick or now)
        if self.average:
            self.average.follow(self.progress)
        hit_time = self.trained >= self.next_at
        hit_mark = bool(self._marks_left and steps >= self._marks_left[0])
        if hit_early := self.trained >= self.early:
            self.early = FOREVER
        if hit_time or hit_mark or hit_early:
            if hit_time:
                self.next_at += self.interval
            while self._marks_left and steps >= self._marks_left[0]:
                self._marks_left.pop(0)
            self._evaluate(model, steps)
        if self.progress >= self._told + 0.01:
            self._told = self.progress
            check(model)
            if self.on_progress:
                self.on_progress(self.progress)
        if self.keep and time.monotonic() > self._kept_at + KEEP_S:
            keep_learner(model, self.folder, "latest", budget=self.state())
            self._keep(model, steps)
        self._tick = time.perf_counter()
        return self.trained < self.budget

    def _keep(self, model, steps: int) -> None:
        if time.monotonic() > self._memory_at + MEMORY_S:
            save_memory(model, self.folder / MEMORY)
            self._memory_at = time.monotonic()
        self.keep(steps=steps, progress=round(self.progress, 4))
        self._kept_at = time.monotonic()

    def finish(self, model, steps: int) -> None:
        """Every run ends with a best version, also one without an exam late enough."""
        if self.best_row is None:
            self._evaluate(model, steps)

    def _alone(self, act) -> dict:
        laps = [lap | {"reference_s": reference_lap(lap["track"], CARS[self.car])}
                for lap in timed_laps(act, self.tracks, self.car)]
        return {"crash_rate": crash_rate(act, self.tracks, car=self.car), "laps": laps}

    def _evaluate(self, model, steps: int) -> None:
        check(model)
        began = time.perf_counter()
        with self.average.driving() if self.average else nullcontext():
            row, score, new_best = self._judge(model, steps)
        if new_best:
            self.best, self.best_row = score, row
        self.latest_row = row
        keep_learner(model, self.folder, "latest", budget=self.state())
        if new_best:
            with self.average.driving() if self.average else nullcontext():    # the next stage goes on with the driver that was examined
                keep_learner(model, self.folder, "best")
            if self.on_best:
                self.on_best(self.folder / "best.zip")
        self.describe(finished=False)
        if self.keep:
            self._keep(model, steps)
        laps = row["laps"]
        print(f"{row['minutes']:6.1f} min {steps:>10,} steps  clean {sum(lap['clean'] for lap in laps)}/{len(laps)}  "
              f"crash rate {row['crash_rate']:.0%}  pace {_pace(laps):.2f}x pole  "
              f"exam {time.perf_counter() - began:.0f} s{'  best so far' if new_best else ''}", flush=True)

    def _judge(self, model, steps: int) -> tuple[dict, float, bool]:
        """Save the driver, examine it, and keep it as the best one if it is. (log row, score, whether it is)

        The best of many noisy marks is partly luck. So a version that seems better races again from other starts, and has
        to be better by the mean of both."""
        keep_model(model, self.folder, "latest")
        act = lambda obs: model.predict(obs, deterministic=True)[0]
        found = self.exam.measure_file(self.folder / "latest.zip") if self.exam else self._alone(act)
        row = {"minutes": round(self.trained / 60, 2), "steps": steps,
               "updates": getattr(model, "_n_updates", None) or getattr(model, "updates", 0),
               **found, "health": health(model)}
        if hasattr(self.exam, "starts"):
            row["starts_by_kind"] = self.exam.starts()
        score = score_of(row, self.most_contacts)
        if self.at_start is None and not self.trained:
            self.at_start = score
        counts = self.progress >= self.first_best
        if self.exam and counts and score > self.best:
            again = self.exam.measure_file(self.folder / "latest.zip", AGAIN_SEED)
            row |= {name: (row[name] + again[name]) / 2 for name in again if name not in ("starts", "circuits")}
            row["starts"] += again["starts"]
            score = score_of(row, self.most_contacts)
        with open(self.folder / "progress.jsonl", "a") as log:
            log.write(json.dumps(row) + "\n")
        new_best = counts and score > self.best
        if new_best:
            keep_model(model, self.folder, "best")
        return row, score, new_best


def _simple_reference(track: str) -> float:
    """Runs from before the reference was written down all used the simple car."""
    return reference_lap(track, CARS["f1"])


def _pace(laps: list[dict]) -> float:
    """Flying laps relative to real pole laps; 3 for a circuit without a clean lap, or for each car that did not get round."""
    def of(lap: dict) -> float:
        share = lap.get("clean_share", float(lap["clean"]))
        if not share:
            return 3.0
        return share * lap["flying_s"] / (lap.get("reference_s") or _simple_reference(lap["track"])) + (1 - share) * 3.0
    return float(np.mean([of(lap) for lap in laps]))


def score_of(row: dict, most_contacts: float | None = None) -> float:
    """Higher is better: clean circuits first, then reliability, then pace. Picks versions and variants alike.
    In races, running into others counts too, and so does passing them.

    `most_contacts`: for each car and minute. A version with more of them loses to any with fewer; among the others the drills
    of the skills that the stage teaches count for most (--skills), because in ordinary races even a good driver meets these
    moments too seldom to tell two versions apart."""
    chosen = 0.0 if most_contacts is None else SKILL_SCORE * row["skills"] - TOO_ROUGH * (row["contacts"] > most_contacts)
    return (chosen - _pace(row["laps"]) - row["crash_rate"] - CONTACT_SCORE * row.get("contacts", 0.0)
            + PASS_SCORE * min(row.get("passes", 0.0), MOST_PASSES))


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


def crash_price(args, progress: float) -> float:
    """Early on a high price teaches cars to stand still; a driver that can drive learns from it to keep clear of the edge."""
    if args.last_crash_price is None:
        return args.crash_price
    return args.crash_price + (args.last_crash_price - args.crash_price) * min(max((progress - 0.2) / 0.4, 0.0), 1.0)


def parse(arguments=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a driver.")
    parser.add_argument("--algo", choices=list(ALGORITHMS), default="ppo")
    parser.add_argument("--tracks", nargs="+", default=["Spielberg"], choices=list(circuits(CARS["f1"])), metavar="TRACK")
    parser.add_argument("--car", choices=list(CARS), default="f1")
    parser.add_argument("--racing", action="store_true", help="small races on the car of the real races (racing.py)")
    parser.add_argument("--extras", nargs="*", default=[], choices=[*SEEN, "past"],
                        help="with --racing: rain and wind, battery and brake balance, flags, older versions as rivals")
    parser.add_argument("--minutes", type=float, help=f"for trying things out; at most and by default {FINAL_MINUTES}")
    parser.add_argument("--steps", type=int, help="stop after so many steps of all cars together instead of by the clock; the minutes only share them out")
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
    parser.add_argument("--steady", action="store_true", help="for every algorithm: the driver is the mean of its latest versions "
                        "(average.py) and the learning rate falls to the same share")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="how much a reward one step later counts")
    parser.add_argument("--least-spread", type=float, default=0.0, help="with --upgraded: an input counts as spread out at least this much")
    parser.add_argument("--keep-lessons", type=float, default=0.0, metavar="WEIGHT", help="apprentice: its lessons go on counting this "
                        "much in ordinary learning, less and less until half of the time")
    parser.add_argument("--bundle", action="store_true",
                        help=f"--steady --gamma {BUNDLE_GAMMA} --least-spread {LEAST_SPREAD} in one, to be tried against a run without")
    parser.add_argument("--most-contacts", type=float, metavar="MARK", help="with --racing: the best version is the one that does "
                        "the drills of --skills best among those with fewer contacts for each car and minute")
    parser.add_argument("--skills", nargs="+", default=["attack"], metavar="DRILL",
                        help="with --most-contacts: drills (drills.py) that choose the best version")
    parser.add_argument("--company", type=float, default=0.0, metavar="SHARE", help="with --mix: at least this share of the time in company, "
                        "also while racing does not pay yet")
    parser.add_argument("--grow", type=float, nargs=2, default=[0.0, 1.0], metavar=("FROM", "TO"),
                        help="with --racing: the part of the way from driving alone to racing that this run covers")
    parser.add_argument("--full-grids", nargs="+", default=[], metavar="TRACK", help="with --racing: circuits on which all 16 cars start a race (racing.py)")
    parser.add_argument("--mix", choices=list(MIXES), help="with --racing: the situations that races begin with (moments.py)")
    parser.add_argument("--crash-price", type=float, default=1.0, metavar="TIMES", help="with --racing: how many times the usual price leaving the road costs")
    parser.add_argument("--last-crash-price", type=float, metavar="TIMES",
                        help="with --racing: the price rises from --crash-price to this one between a fifth and three fifths of the run")
    parser.add_argument("--pass-worth", type=float, default=1.0, metavar="TIMES", help="with --racing: how many times the usual worth a place won or lost has")
    parser.add_argument("--chase-worth", type=float, default=0.0, metavar="PLACES", help="with --racing: what catching and passing a car brings in on the way, metre by metre, in places")
    parser.add_argument("--mirror", action="store_true", help="with --racing: every second car drives the mirror image of its circuit (mirror.py)")
    parser.add_argument("--blind", action="store_true", help="with --racing: half of the cars do not see hills, banking and kerbs (split.py)")
    parser.add_argument("--start-from", type=Path, metavar="MODEL", help="best.zip or latest.zip of a run whose learner goes on in this one")
    parser.add_argument("--resume", metavar="NAME", help="go on with a run that was cut short; it keeps its own settings")
    parser.add_argument("--name", help="run folder name")
    parser.add_argument("--keep-in", type=Path, metavar="FOLDER", help="a shared folder in which the run is kept every few minutes (keep.py), so that "
                        "--resume goes on with it on any computer")
    args = parser.parse_args(arguments)
    if args.resume:
        return args
    if args.stage and args.minutes is not None:
        parser.error(f"the {args.stage} stage always takes {STAGES[args.stage]} minutes")
    if args.stage and args.cars is not None:
        parser.error("the number of cars in a stage is that of the algorithm")
    args.minutes = STAGES[args.stage or "final"] if args.minutes is None else args.minutes
    if not 0 < args.minutes <= FINAL_MINUTES:
        parser.error(f"every algorithm trains for at most {FINAL_MINUTES} minutes")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be above 0")
    if args.variant not in VARIANTS[args.algo]:
        parser.error(f"{args.algo} has these variants: {', '.join(VARIANTS[args.algo])}")
    if args.extras and not args.racing:
        parser.error("--extras belong to --racing")
    if (args.mirror or args.blind or args.crash_price != 1.0 or args.last_crash_price or args.pass_worth != 1.0 or args.chase_worth) and not args.racing:
        parser.error("--mirror, --blind, --crash-price, --pass-worth and --chase-worth belong to --racing")
    if args.race_focus and not args.racing:
        parser.error("--race-focus belongs to --racing")
    if set(args.full_grids) - set(args.tracks) or args.full_grids and not (args.racing and "aware" in args.extras):
        parser.error("--full-grids needs --racing, --extras aware and circuits of --tracks")
    if args.mix and not (args.racing and {"aware", "flags"} <= set(args.extras)):
        parser.error("--mix needs --racing and --extras aware flags")
    if not 0 <= args.company < 1 or args.company and not args.mix:
        parser.error("--company is a share below 1 and needs --mix")
    if not 0 <= args.grow[0] <= args.grow[1] <= 1:
        parser.error("--grow takes two numbers from 0 to 1, the smaller one first")
    if args.most_contacts is not None:
        from .drills import DRILLS
        if unknown := set(args.skills) - set(DRILLS):
            parser.error(f"--skills: no drill called {', '.join(sorted(unknown))}")
    if args.most_contacts is not None and not args.racing:
        parser.error("--most-contacts belongs to --racing")
    if args.keep_lessons and args.algo != "apprentice":
        parser.error("--keep-lessons belongs to the apprentice")
    if args.bundle:
        if not args.upgraded:
            parser.error("--bundle builds on --upgraded")
        args.steady, args.gamma, args.least_spread = True, BUNDLE_GAMMA, LEAST_SPREAD
    if not 0 < args.gamma < 1:
        parser.error("--gamma must lie between 0 and 1")
    args.decay = args.decay or args.steady or bool(args.stage)
    return args


def _settings(args: argparse.Namespace) -> tuple[argparse.Namespace, Path]:
    """The settings of a new run, whose folder is made here, or those of the one that goes on."""
    if args.resume:
        if args.keep_in:
            keep.take(args.resume, Path("runs"), args.keep_in, keep.myself(Path("runs")))
        folder = Path("runs") / args.resume
        if not (folder / "config.json").exists():
            raise SystemExit(f"there is no run {folder}")
        if reason := why_broken(folder):
            raise SystemExit(f"{folder} stopped for good: {reason}")
        if is_finished(folder):
            raise SystemExit(f"{folder} has used up its time; build on it with --start-from {folder / 'best.zip'}")
        kept = json.loads((folder / "config.json").read_text())
        return argparse.Namespace(**(vars(parse([])) | kept | {"resume": args.resume, "keep_in": args.keep_in})), folder
    if args.keep_in and args.name and keep.note_of(args.name, args.keep_in):
        raise SystemExit(f"{args.name} is already in {args.keep_in}; go on with --resume {args.name}")
    folder = Path("runs") / (args.name or f"{args.algo}_{args.tracks[0]}_{args.seed}")
    if folder.exists():
        raise SystemExit(f"{folder} already exists; choose another --name, or go on with --resume {folder.name}")
    if args.start_from:
        _check_same_driver(args)
    args.cars = args.cars or _filling(ALGORITHMS[args.algo][0], args)
    args.device = args.device or ("cuda" if ALGORITHMS[args.algo][1] and torch.cuda.is_available() else "cpu")
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    return args, folder


def _filling(cars: int, args: argparse.Namespace) -> int:
    """About as many cars, but so many that they fill the races on every circuit."""
    if not args.racing:
        return cars
    from .racing import RACERS
    from .tales import FIELD
    one_race_each = len(args.tracks) * (FIELD if args.full_grids else RACERS - 1)
    return max(round(cars / one_race_each), 1) * one_race_each


def _check_same_driver(args: argparse.Namespace) -> None:
    """A learner only goes on with the network and the inputs it was made for."""
    before = json.loads((args.start_from.parent / "config.json").read_text())
    for name in ("algo", "variant", "car", "racing", "extras", "upgraded", "least_spread"):
        old, new = before.get(name, 0.0 if name == "least_spread" else None), getattr(args, name)
        if (set(old or ()) - {"past"} != set(new) - {"past"}) if name == "extras" else old != new:
            raise SystemExit(f"{args.start_from} was trained with --{name} {old}, this run has {new}")


def main() -> None:
    args, folder = _settings(parse())
    saved, same_run = None, bool(args.resume)
    if same_run:
        saved = read_learner(learner_file(folder, "latest"), args.device)
    elif args.start_from:
        saved = read_learner(learner_file(args.start_from.parent, args.start_from.stem), args.device)

    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")   # matrix products with 10 instead of 23 bits after the point
    # A run that goes on meets other luck, or it would see the start of its circuits a second time.
    seed = args.seed if not same_run else int(np.random.SeedSequence([args.seed, saved["learner"]["steps"]]).generate_state(1)[0])
    if args.racing:
        from .split import SplitRacingVecEnv
        extras = known(set(args.extras) - {"past"})
        env = exam = SplitRacingVecEnv(args.tracks, args.cars, args.car, seed, args.processes,
                                       tuple(args.skills) if args.most_contacts is not None else (), extras=extras,
                                       randomise=args.randomise, mirror=args.mirror, blind=args.blind, crash_price=args.crash_price, pass_worth=args.pass_worth, chase_worth=args.chase_worth, **({"race_focus": True} if args.race_focus else {}),
                                       **({"mix": args.mix, "company": args.company} if args.mix else {}),
                                       **({"full_grids": tuple(args.full_grids)} if args.full_grids else {}))
    else:
        env, exam = F1VecEnv(args.tracks, args.cars, args.car, seed, randomise=args.randomise), None
    budget = Budget(folder, args.tracks, args.car, args.minutes, args.evaluations, exam, most_contacts=args.most_contacts,
                    first_best=FIRST_BEST if args.steady else 0.0, all_steps=args.steps)
    if saved and not same_run:
        budget.early = EARLY_S
    budget.builds_on = bool(args.start_from and args.decay)
    model = build(args.algo, env, args.seed, budget.decayed if args.decay else float, args.device, args.variant, args.upgraded,
                  args.steady, args.gamma, args.least_spread, args.keep_lessons)
    if saved:
        load_learner(model, saved["learner"], same_run)
    if budget.builds_on and hasattr(model, "explore"):
        model.rate_share = later_share
    if args.steady:
        budget.average = Average(model, budget.builds_on)
    if same_run:
        budget.load(saved["budget"])
        remembered = load_memory(model, folder / MEMORY)
        if remembered and hasattr(model, "refill"):
            model.refill = 0
        elif remembered and hasattr(model, "learning_starts"):
            model.learning_starts = model.num_timesteps
        with open(folder / "taken_over.jsonl", "a") as log:
            log.write(json.dumps({"steps": saved["learner"]["steps"], "memory": remembered if any(hasattr(model, name) for name in ("replay", "replay_buffer", "_blocks")) else None}) + "\n")
    if args.keep_in:
        budget.keep = partial(keep.give, folder, args.keep_in, keep.myself(Path("runs")))
    if args.racing:
        first, last = args.grow
        budget.on_progress = lambda progress: env.grow(first + (last - first) * progress, crash_price(args, progress))
        budget.on_progress(budget.progress)
    if "past" in args.extras:
        budget.on_best = env.remember
        if args.start_from and Path(args.start_from).exists():
            env.remember(args.start_from)       # the driver this stage begins with is the first rival
        if (folder / "best.zip").exists():
            env.remember(folder / "best.zip")
    try:
        if hasattr(model, "explore"):
            from .parallel import train as train_parallel
            train_parallel(model, env, budget)
        else:
            model.learn(FOREVER, callback=_callbacks(budget, args.upgraded), reset_num_timesteps=False)
    except keep.Taken as problem:       # only one of two may go on, and the other one is ahead
        env.close()
        raise SystemExit(str(problem))
    except (Broken, ValueError, FloatingPointError) as problem:
        if not isinstance(problem, Broken):      # Torch refuses to draw from a distribution of numbers that are none, before `check` sees them
            try:
                check(model)
                raise problem
            except Broken as found:
                problem = found
        give_up(folder, str(problem))
        if budget.keep:
            budget.keep(finished=True)
        env.close()
        raise SystemExit(f"{folder} stopped for good: {problem}")
    budget.finish(model, getattr(model, "steps", None) or model.num_timesteps)
    with budget.average.driving() if budget.average else nullcontext():
        keep_model(model, folder, "latest")
    keep_learner(model, folder, "latest", budget=budget.state())
    budget.describe(finished=True)
    if budget.keep:
        budget.keep(finished=True, progress=1.0)
    (folder / MEMORY).unlink(missing_ok=True)
    env.close()


if __name__ == "__main__":
    main()
