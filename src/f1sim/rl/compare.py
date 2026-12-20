"""The comparison of all algorithms after their final runs, with the hand-built expert as a fixed reference.

    python -m f1sim.rl.compare                 every final run that has finished
    python -m f1sim.rl.compare one_circuit     only this stage

Two views. Equal time: the best version of each 40-minute run, measured here on fresh starts that training never
used to pick it. Equal steps: what the training logs say at the step count the slowest algorithm reached.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver
from f1sim.track.road import reference_lap

from .algorithms import ALGORITHMS
from .env import Episodes
from .evaluate import REPORT_CARS, REPORT_SEED, TIME_LIMIT_S, load_policy
from .store import is_finished
from .train import score_of
from .tune import EXPERIMENTS, RUNS, UNSEEN

LAPPERS = 24              # cars that start from slightly different places, to see how steady the lap is
START_SPREAD_M = 1.5


def measure(driver, track: str, car: str, starts: int = REPORT_CARS, lappers: int = LAPPERS) -> dict:
    """`driver(sim)` returns act(). Crash rate over random starts of 60 s, and flying laps after a standing lap."""
    rng = np.random.default_rng(REPORT_SEED)
    laps = _flying_laps(driver, track, car, lappers, rng)
    clean = laps[~np.isnan(laps)]
    mean = float(clean.mean()) if len(clean) else None
    return {"track": track, "crash_rate": _crash_rate(driver, track, car, starts), "clean_laps": len(clean) / lappers,
            "lap_s": mean, "spread_s": float(clean.std()) if len(clean) else None,
            "pace": mean and mean / reference_lap(track, CARS[car])}


def _crash_rate(driver, track, car, starts, seconds: float = 60.0) -> float:
    steps = int(seconds * 20)
    runs = Episodes([track], starts, car, steps + 1, np.random.default_rng(REPORT_SEED))
    for c in range(starts):
        runs.spawn(c)
    act, failed = driver(runs.sim), np.zeros(starts, dtype=bool)
    for _ in range(steps):
        failed |= runs.step(act())[1]
    return float(failed.mean())


def _flying_laps(driver, track, car, lappers, rng) -> np.ndarray:
    sim = BatchSim([track], lappers, car)
    for c, lateral in enumerate(rng.uniform(-START_SPREAD_M, START_SPREAD_M, lappers)):
        sim.place(c, 0.0, lateral)
    act, laps = driver(sim), np.full(lappers, np.nan)
    while (~sim.off).any() and sim.t.max() < TIME_LIMIT_S:
        sim.step(act())
        done = (sim.laps >= 2) & ~sim.off
        laps[done] = sim.last_lap[done]
        sim.off |= done  # freeze, so that a later crash cannot change the result
    return laps


def at_equal_steps(folders: list[Path]) -> dict[str, dict]:
    """Best logged evaluation of each run within the number of steps that the slowest run reached."""
    logs = {f.name: [json.loads(line) for line in (f / "progress.jsonl").read_text().splitlines()] for f in folders}
    limit = min(rows[-1]["steps"] for rows in logs.values())
    picked = {}
    for name, rows in logs.items():
        eligible = [r for r in rows if r["steps"] <= limit]
        trained = [r for r in eligible if r["steps"] > 0]
        picked[name] = max(trained, key=score_of) if trained else {**eligible[0], "note": "no trained eval <= limit"}
    return picked


def _trained(path: Path):
    policy = load_policy(path)
    return lambda sim: lambda: policy(sim.observe())


def _line(name: str, rows: list[dict], steps: str) -> str:
    clean = [r for r in rows if r["pace"]]
    share = np.mean([r["clean_laps"] for r in rows])
    pace = f"{np.mean([r['pace'] for r in clean]):.3f}" if clean else "no lap"
    lap = f"{clean[0]['lap_s']:.2f} s" if len(rows) == 1 and clean else f"{len(clean)} of {len(rows)} circuits"
    spread = f"{np.mean([r['spread_s'] for r in clean]):.2f} s" if clean else ""
    return f"| {name} | {steps} | {lap} | {pace} | {spread} | {share:.0%} | {np.mean([r['crash_rate'] for r in rows]):.1%} |"


def report(stage: str) -> tuple[str, dict]:
    """Markdown and raw figures for one stage."""
    folders = [f for f in (RUNS / f"{stage}_{a}" for a in ALGORITHMS) if is_finished(f)]
    if not folders:
        raise FileNotFoundError(f"no finished run of {stage}")
    config = json.loads((folders[0] / "config.json").read_text())
    sets = {"trained circuits": config["tracks"]} | ({"never seen": list(UNSEEN)} if stage == "many_circuits" else {})
    drivers = {f.name.removeprefix(f"{stage}_"): _trained(f / "best.zip") for f in folders}
    drivers["expert (reference, does not learn)"] = lambda sim: ExpertDriver(sim).act
    raw, text = {}, [f"# {stage}", "", f"Not finished or missing: {', '.join(a for a in ALGORITHMS if RUNS / f'{stage}_{a}' not in folders) or 'none'}"]
    for title, tracks in sets.items():
        text += ["", f"## Equal time, {title}", "", "| driver | steps | lap | pace vs real lap | lap spread | clean laps | crash rate |",
                 "|---|---|---|---|---|---|---|"]
        for name, driver in drivers.items():
            rows = [measure(driver, track, config["car"]) for track in tracks]
            raw[f"{title}/{name}"] = rows
            folder = RUNS / f"{stage}_{name}"
            steps = f"{json.loads((folder / 'progress.jsonl').read_text().splitlines()[-1])['steps']:,}" if folder in folders else ""
            text.append(_line(name, rows, steps))
            print(text[-1], flush=True)
    picked = at_equal_steps(folders)
    raw["equal_steps"] = picked
    text += ["", "## Equal steps, from the training logs (48 starts)", "", "| run | steps | minutes | score (higher is better) | crash rate |", "|---|---|---|---|---|"]
    text += [
        f"| {n} | {r['steps']:,} | {r['minutes']:.0f} | n/a ({r['note']}) | n/a |"
        if "note" in r else
        f"| {n} | {r['steps']:,} | {r['minutes']:.0f} | {score_of(r):.2f} | {r['crash_rate']:.0%} |"
        for n, r in picked.items()
    ]
    return "\n".join(text), raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", choices=list(EXPERIMENTS), metavar="STAGE")
    args = parser.parse_args()
    Path("out").mkdir(exist_ok=True)
    for stage in args.stages or EXPERIMENTS:
        try:
            text, raw = report(stage)
        except FileNotFoundError as missing:
            print(missing)
            continue
        (Path("out") / f"comparison_{stage}.md").write_text(text + "\n", encoding="utf-8")
        (Path("out") / f"comparison_{stage}.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
