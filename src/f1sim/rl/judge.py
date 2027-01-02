"""Which algorithm is better, over several seeds and beside the rule driver.

    python -m f1sim.rl.judge racing                 every finished run runs/<stage>_<algorithm> and ..._s<seed>
    python -m f1sim.rl.judge racing --starts 600    quicker, for a first look
    python -m f1sim.rl.judge drive --on checking    on circuits that nobody trained on: Imola, Jeddah and Lusail
    python -m f1sim.rl.judge craft --on unseen      Silverstone and Suzuka: once, after the winner is chosen
    python -m f1sim.rl.judge drive --latest         the last version of every run instead of its best

The best version of every run takes the final exam and all drills, from starts that training never used. One run says little:
the same algorithm with another seed has ended with 4% and with 94% of its cars off. So "better" needs SEEDS runs of each and
every run of the one ahead of every run of the other. Two equal algorithms with three seeds each still come out like that in
1 of 10 comparisons, so a verdict from three seeds is a strong hint and no proof. Everything else is "no difference shown".
In the drills only "done" gets a verdict: a driver that goes off at once also touches nobody.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from f1sim.car.params import CARS

from .algorithms import ALGORITHMS
from .drills import Part, together
from .driver import keep_twin, plain
from .evaluate import RACE_REPORT_STARTS, REPORT_SEED
from .workers import Workers, split
from .store import is_finished, why_broken
from .train import _pace
from .tune import CHECKING, UNSEEN

RUNS, SEEDS = Path("runs"), 3
BY_LUCK = 0.1       # of the comparisons of two equal algorithms with SEEDS runs each end with all runs of one ahead
RULES = "rule driver"
# figure: (title, whether more is better, how it is shown)
FIGURES = {"pace": ("pace, real pole = 1", False, "{:.3f}"), "clean": ("laps finished", True, "{:.0%}"),
           "crash_rate": ("cars off in a minute", False, "{:.1%}"), "contacts": ("contacts per car and minute", False, "{:.3f}"),
           "passes": ("passes per car and minute", True, "{:.3f}")}
# Only told: nobody has shown that more or less of them is better.
TOLD = {"near_misses": ("near misses per car and minute", "{:.3f}"), "steering": ("steering change per step", "{:.4f}"),
        "wear": ("tyre wear in a minute", "{:.4f}"), "charge": ("battery charge on average", "{:.0%}"), "worst": ("cars off in a minute, worst circuit", "{:.1%}")}
CIRCUITS = {"training": None, "checking": CHECKING, "unseen": UNSEEN}


def figures(exams: list[dict], drills: list[dict], circuits: list[int]) -> dict[str, float]:
    """One number for each figure, from the parts of one driver's exam."""
    laps = [lap for part in exams for lap in part["laps"]]
    found = {name: float(np.average([part[name] for part in exams], weights=circuits)) for name in ("crash_rate", "contacts", "passes")}
    found |= {name: float(np.average([part[name] for part in exams], weights=circuits)) for name in ("near_misses", "steering", "wear", "charge")}
    found["worst"] = max(row["crash_rate"] for part in exams for row in part["circuits"])
    found |= {"pace": _pace(laps), "clean": float(np.mean([lap["clean_share"] for lap in laps]))}
    for drill, marks in together(drills, circuits).items():
        found |= {f"{drill}: {what}": marks[what] for what in ("done", "contacts", "lost")}
    return found


def describe(figure: str) -> tuple[str, bool, str]:
    if figure in FIGURES:
        return FIGURES[figure]
    if figure in TOLD:
        return TOLD[figure][0], False, TOLD[figure][1]
    drill, what = figure.split(": ")
    return {"done": (f"{drill}, done", True, "{:.0%}"), "contacts": (f"{drill}, contacts per car", False, "{:.3f}"),
            "lost": (f"{drill}, cars out", False, "{:.1%}")}[what]


def better(a: list[float], b: list[float], more: bool) -> int:
    """1 when every run of `a` beats every run of `b`, -1 the other way round, 0 when nothing is shown."""
    if min(len(a), len(b)) < SEEDS:
        return 0
    sign = 1 if more else -1
    a, b = sign * np.array(a), sign * np.array(b)
    return int(a.min() > b.max()) - int(b.min() > a.max())


def runs_of(stage: str, folder: Path = RUNS) -> dict[str, list[Path]]:
    """The finished runs of each algorithm in this stage."""
    found = {algo: [f for f in [folder / f"{stage}_{algo}", *sorted(folder.glob(f"{stage}_{algo}_s[0-9]*"))] if is_finished(f)]
             for algo in ALGORITHMS}
    return {algo: folders for algo, folders in found.items() if folders}


def report(stage: str, marks: dict[str, list[dict]]) -> str:
    """Markdown. `marks`: for each driver the figures of each of its runs; the rule driver has one."""
    names = list(marks)
    text = [f"# {stage}", "", "Runs: " + ", ".join(f"{name} {len(marks[name])}" for name in names if name != RULES),
            "", "Middle run, and the range over the runs.", "", f"| figure | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]
    verdicts, compared = [], 0
    for figure in marks[names[0]][0]:
        title, more, shown = describe(figure)
        values = {name: [run[figure] for run in marks[name]] for name in names}
        cell = lambda v: shown.format(np.median(v)) + (f" ({shown.format(min(v))} to {shown.format(max(v))})" if len(v) > 1 else "")
        text.append(f"| {title} | {' | '.join(cell(values[name]) for name in names)} |")
        if figure not in FIGURES and not figure.endswith(": done"):
            continue
        for a, b in combinations([name for name in names if name != RULES and len(marks[name]) >= SEEDS], 2):
            compared += 1
            if sign := better(values[a], values[b], more):
                verdicts.append(f"- {title}: {a if sign > 0 else b} is better than {b if sign > 0 else a}.")
    text += ["", "## What the runs show", ""]
    few = [name for name in names if name != RULES and len(marks[name]) < SEEDS]
    if few:
        text += [f"No verdict on {', '.join(few)}: fewer than {SEEDS} seeds.", ""]
    text += verdicts or ["No difference shown."]
    if verdicts:
        text += ["", f"Everything else: no difference shown. Of {compared} comparisons, luck alone would make about {BY_LUCK * compared:.0f} look like a difference."]
    return "\n".join(text)


def measured(stage: str, runs: dict[str, list[Path]], starts: int, processes: int, on: str = "training",
             which: str = "best", twin: bool = False) -> dict[str, list[dict]]:
    """Figures of every run and of the rule driver. What was measured before with as many starts is read from the run's judged.json."""
    config = json.loads((next(iter(runs.values()))[0] / "config.json").read_text())
    if not config["racing"]:
        raise SystemExit("these runs did not race; compare.py is for them")
    tracks = list(CIRCUITS[on] or config["tracks"])
    parts, mark = split(tracks, processes), label(on, which) + "_twin" * twin
    options = {"car": config["car"], "extras": tuple(name for name in config["extras"] if name != "past")}
    asked = {"starts": starts, "seed": REPORT_SEED, "tracks": tracks, **{k: list(v) if isinstance(v, tuple) else v for k, v in options.items()}}
    workers = Workers(Part, [(first, names, options | {"circuits": len(tracks), "seed": REPORT_SEED}, starts) for first, names in parts])

    def its(path: Path) -> str:
        return str(keep_twin(Path(plain(path)), CARS[options["car"]], options["extras"])) if twin else plain(path)

    def of(path: Path | None, kept: Path) -> dict:
        before = json.loads(kept.read_text()) if kept.exists() else {}
        changed = path.stat().st_mtime if path else 0.0
        if before.get("asked") == asked and before.get("driver") == changed:
            return before["figures"]
        exams, drills = zip(*workers.ask("both", [(path and its(path),)] * len(parts)))
        found = figures(exams, drills, [len(names) for _, names in parts])
        kept.write_text(json.dumps({"asked": asked, "driver": changed, "figures": found}, indent=1))
        print(f"{path or RULES}: pace {found['pace']:.3f}, {found['crash_rate']:.1%} off, {found['contacts']:.3f} contacts", flush=True)
        return found

    try:
        Path("out").mkdir(exist_ok=True)
        # The rules may have changed since the last time, so their figures are not kept.
        (rules := Path("out") / f"judged_{stage}{mark}_rules.json").unlink(missing_ok=True)
        return {algo: [of(f / f"{which}.zip", f / f"judged{mark}.json") for f in folders] for algo, folders in runs.items()} | {RULES: [of(None, rules)]}
    finally:
        workers.close()


def label(on: str, which: str) -> str:
    """For the names of files; empty for the best versions on the circuits of the training."""
    return (f"_{on}" if on != "training" else "") + (f"_{which}" if which != "best" else "")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage")
    parser.add_argument("--starts", type=int, default=RACE_REPORT_STARTS)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--on", choices=list(CIRCUITS), default="training")
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--twin", action="store_true", help="ask every driver twice, as it is and in the mirror, and take the mean")
    args = parser.parse_args(argv)
    runs = runs_of(args.stage)
    if not runs:
        parser.error(f"no finished run of {args.stage}")
    which = "latest" if args.latest else "best"
    broken = [f"{f.name} ({why_broken(f)})" for f in sorted(RUNS.glob(f"{args.stage}_*")) if why_broken(f)]
    text = report(args.stage, measured(args.stage, runs, args.starts, args.processes, args.on, which, args.twin))
    text += f"\n\nCircuits: {args.on}. Versions: {which}{', asked twice' * args.twin}." + (f"\n\nFailed seeds: {', '.join(broken)}." if broken else "")
    (Path("out") / f"judged_{args.stage}{label(args.on, which)}{'_twin' * args.twin}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
