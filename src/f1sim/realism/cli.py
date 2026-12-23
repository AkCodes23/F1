"""The command `python -m f1sim.realism`."""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import f1sim
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.track.fast_line import CACHE

from .against import as_text, compare
from .figures import FAIL, PASS
from .lap import CAR, REFERENCE, has_estimated_widths, measure_circuit, over_groups
from .report import markdown

VERSION = 1


def code_version() -> str:
    """Commit of the f1sim that was measured, with a + where files differ from it."""
    folder = Path(f1sim.__file__).parent
    try:
        run = lambda *words: subprocess.run(["git", "-C", str(folder), *words], capture_output=True, text=True, check=True, timeout=20).stdout
        return run("rev-parse", "--short", "HEAD").strip() + "+" * bool(run("status", "--porcelain", "--", ".").strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def one_circuit(circuit: str, quick: bool, lines: Path) -> dict:
    """Everything of one circuit. `driven` holds the power samples, which are averaged over groups of circuits later."""
    done = measure_circuit(circuit, lines) | {"driven": None}
    if not quick:
        from . import pits, power, tyres  # these load the compiled simulator
        done["driven"] = power.driven_power(circuit)
        done["figures"] += [power.end_figure(circuit, done["driven"]), pits.lane_figure(circuit), *tyres.tyre_figures(circuit)]
    return done


def _over_all(measured: list[dict], names: list[str], quick: bool, races: Path | None) -> list[dict]:
    """The figures that belong to more than one circuit."""
    if quick:
        return over_groups(measured)
    from . import pits, power, race_laps, tyres
    return [*over_groups(measured), *power.group_figures({m["circuit"]: m["driven"] for m in measured}), *pits.standing_figures(),
            *tyres.loss_overall([f for m in measured for f in m["figures"]]), *race_laps.race_figures(names, races)]


def build(names: list[str], quick: bool = False, jobs: int = 1, lines: Path = CACHE, races: Path | None = None, say=print) -> dict:
    work, measured = partial(one_circuit, quick=quick, lines=lines), []
    with ProcessPoolExecutor(jobs) if jobs > 1 else _Here() as pool:
        for done in pool.map(work, names):  # in the order of `names`, whoever is ready first
            measured.append(done)
            say(f"{done['circuit']}: {_lap_of(done)}")
    figures = [f for m in measured for f in m["figures"]] + _over_all(measured, names, quick, races)
    for f in figures:
        if f["where"] not in names:  # a mean: over which circuits
            f["over"] = [m["circuit"] for m in measured if f["where"] in (m["group"], "all circuits")]
    about = [{"circuit": m["circuit"], "group": m["group"], "used_for_fitting": m["group"] == "fit",
              "estimated_widths": has_estimated_widths(m["circuit"]), "corners": m["corners"]} for m in measured]
    return {"version": VERSION, "car": CAR, "made": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "code": code_version(),
            "quick": quick, "circuits": about, "figures": figures}


class _Here:
    """A pool of nobody else."""
    map = staticmethod(map)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def _lap_of(done: dict) -> str:
    if done["why"]:
        return done["why"]
    f = next(f for f in done["figures"] if f["what"] == "ideal lap")
    return f"ideal {f['ours']:.2f} s, real {f['real']:.2f} s, {f['error']:+.1f}% {f['verdict']}"


def write(report: dict, folder: Path) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    data, text = folder / "realism.json", folder / "realism.md"
    data.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    text.write_text(markdown(report), encoding="utf-8")
    return data, text


def read(file: Path) -> dict:
    try:
        report = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read the earlier report {file}: {error}") from None
    if not isinstance(report, dict) or report.get("version") != VERSION or "figures" not in report:
        raise ValueError(f"{file} is not a report of this version; make it again")
    return report


def parse(words=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="f1sim-realism", description=f"How far {CAR} is from the real car, on every circuit.")
    parser.add_argument("--quick", action="store_true", help="only what follows from the ideal lap")
    parser.add_argument("--circuits", nargs="+", metavar="circuit", default=list(CIRCUITS), help="default: all")
    parser.add_argument("--against", type=Path, metavar="old.json", help="also show what got better and worse since that report")
    parser.add_argument("--races", type=Path, metavar="folder", help="races of tools/race_event_log.py, for overtakes and safety cars")
    parser.add_argument("--jobs", type=int, default=1, help="processes to work with")
    parser.add_argument("--out", type=Path, default=Path("out"), help="folder for realism.json and realism.md")
    parser.add_argument("--lines", type=Path, default=CACHE, help="folder where racing lines are kept")
    args = parser.parse_args(words)
    if unknown := [c for c in args.circuits if c not in CIRCUITS]:
        parser.error(f"unknown circuit {', '.join(unknown)}; choose from {', '.join(CIRCUITS)}")
    if args.races and not any(args.races.glob("*.jsonl")):
        parser.error(f"no races (*.jsonl) in {args.races}; write some with tools/race_event_log.py")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    args.circuits = [c for c in CIRCUITS if c in args.circuits]  # each once, always in the same order
    try:
        args.before = read(args.against) if args.against else None
    except ValueError as error:
        parser.error(str(error))
    return args


def main(words=None) -> None:
    args = parse(words)
    if not (REFERENCE / "laps.json").is_file():
        print("No real laps here (data/reference), so nothing can be compared with them. Fetch them with tools/fetch_real_laps.py.")
    report = build(args.circuits, args.quick, args.jobs, args.lines, args.races, say=lambda text: print(text, flush=True))
    if args.before:
        report["against"] = compare(args.before, report)
    files = write(report, args.out)
    print()
    print(markdown(report))
    count = lambda verdict: sum(f["verdict"] == verdict for f in report["figures"] if f["where"] in args.circuits)
    print(f"Figures of single circuits: {count(PASS)} pass, {count(FAIL)} fail. Written to {files[0]} and {files[1]}")
    if args.before:
        print(as_text(report["against"], shown=15))
