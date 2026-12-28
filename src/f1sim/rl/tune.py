"""Equal treatment for every algorithm: the same tuning rounds, then the same final runs.

    f1sim-tune tuning                     five rounds; in each, one variant of every algorithm, side by side
    f1sim-tune one_circuit many_circuits  then the best variant of every algorithm, side by side
    f1sim-tune tuning one_circuit --algos ppo sac

Every stage of an algorithm has one folder in runs/. Stages that are finished are not run again.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

from f1sim.car.params import CARS
from f1sim.track.road import circuits

from .algorithms import ALGORITHMS, VARIANTS
from .resume import learner_file
from .store import forget_models, is_finished
from .train import score_of

THREADS = 2          # per training; together they must leave the computer usable
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)  # other programs go first (Windows)
GPU_RUN_GB, CPU_RUN_GB, RESERVE_GB = 3.2, 0.5, 1.0   # memory a training asks for, measured; and what others keep
GROWTH_GB, DISK_LEFT_GB = 5.0, 5.0   # what we count on Windows adding to its own page file, if the disk keeps this much
RUNS = Path("runs")
# Four kinds of road, because every circuit more means fewer laps on each: slow, fast, twisty with stops, and walls.
RACING_CIRCUITS = ("Spielberg", "Monza", "Sakhir", "Budapest")
RACING_MANY_CIRCUITS = ("Spielberg", "Monza", "Sakhir", "Budapest", "Spa", "Montreal", "Austin", "Melbourne",
                        "Catalunya", "YasMarina", "Monaco", "Singapore")
UNSEEN = ("Silverstone", "Suzuka")  # never trained on, so they can test what a driver learned in general
CHECKING = ("Imola", "Jeddah", "Lusail")    # not trained on in races either: for the marks of a stage, so that UNSEEN stays unseen to the end
EXPERIMENTS: dict[str, list[str]] = {
    "one_circuit": ["--tracks", "Spielberg"],
    "many_circuits": ["--tracks", *(name for name in circuits(CARS["f1"]) if name not in UNSEEN)],
    "realistic_car": ["--tracks", "Spielberg", "--car", "f1-2025"],
    "racing": ["--racing", "--car", "f1-2025-calibrated", "--tracks", *RACING_CIRCUITS],
    "racing_many": ["--racing", "--randomise", "--car", "f1-2025-calibrated", "--tracks", *RACING_MANY_CIRCUITS],
    "racing_aggressive": ["--racing", "--upgraded", "--randomise", "--race-focus", "--car", "f1-2025-calibrated",
                          "--tracks", *RACING_MANY_CIRCUITS],
}
TUNING_EVALUATIONS, FINAL_EVALUATIONS = 15, 20   # an exam takes the time of about 10 s of training for every circuit of a process


def run_name(algo: str, variant: str) -> str:
    return f"tune_{algo}_{variant}"


def scores(algo: str, runs: Path = RUNS) -> dict[str, float]:
    """Best score each variant reached, by the rule that also picks the best version within a run."""
    from f1sim.viewer.session import read_progress

    found = {}
    for variant in VARIANTS[algo]:
        folder = Path(runs) / run_name(algo, variant)
        if not is_finished(folder):
            raise FileNotFoundError(f"{algo} has not finished its tuning: {variant!r} is missing")
        found[variant] = max(map(score_of, read_progress(folder)))
    return found


def winner(algo: str, runs: Path = RUNS) -> str:
    found = scores(algo, runs)
    return max(found, key=found.get)


def job(algo: str, variant: str, name: str, stage: str, evaluations: int, extra=()) -> list[str]:
    return ["--algo", algo, "--variant", variant, "--stage", stage, "--name", name, "--threads", str(THREADS),
            "--evaluations", str(evaluations), *extra]


def rounds(algos: list[str]) -> list[list[list[str]]]:
    """Tuning: round k tries the k-th variant of every algorithm, under the same load as the final runs.

    An algorithm that is tuned alone tries all its variants at once, so that its load is the same too.
    """
    if len(algos) == 1:
        return [[job(algos[0], v, run_name(algos[0], v), "tuning", TUNING_EVALUATIONS) for v in VARIANTS[algos[0]]]]
    count = max(len(VARIANTS[a]) for a in algos)
    return [[job(a, list(VARIANTS[a])[k], run_name(a, list(VARIANTS[a])[k]), "tuning", TUNING_EVALUATIONS)
             for a in algos] for k in range(count)]


def free_memory_gb() -> float:
    """Memory that programs can still ask for. Windows counts the page file too; elsewhere it is not checked."""
    if os.name != "nt":
        return float("inf")

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("ram", "ram_free", "commit", "commit_free", "space", "space_free", "more")]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.commit_free / 1024**3


def page_file_growth_gb(disk_free_gb: float) -> float:
    """Windows shrinks a page file it manages itself and extends it again when programs ask for more."""
    return min(max(disk_free_gb - DISK_LEFT_GB, 0.0), GROWTH_GB)


def groups(jobs: list[list[str]], free_gb: float) -> list[list[list[str]]]:
    """All final runs side by side, so that they share one load. One at a time if memory is too short for that, and
    always when racing: such a run fills the processor with its circuits, and most want the graphics card too."""
    heavy = [j for j in jobs if ALGORITHMS[j[j.index("--algo") + 1]][1]]
    racing = any("--racing" in j for j in jobs)
    if not racing and GPU_RUN_GB * len(heavy) + CPU_RUN_GB * (len(jobs) - len(heavy)) + RESERVE_GB <= free_gb:
        return [jobs]
    return [[j] for j in jobs]


def train_side_by_side(jobs: list[list[str]], gpu_python: str | None) -> list[str]:
    """Run several trainings at once and wait for them, leaving out finished ones. Names those that failed."""
    env = os.environ | {"OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS), "OPENBLAS_NUM_THREADS": "1",
                        "NUMBA_NUM_THREADS": str(THREADS)}
    started = []
    for arguments in jobs:
        algo, name = arguments[arguments.index("--algo") + 1], arguments[arguments.index("--name") + 1]
        if is_finished(RUNS / name):
            continue
        if learner_file(RUNS / name, "latest").exists():     # cut short: it goes on
            arguments = ["--resume", name]
        python = gpu_python if gpu_python and ALGORITHMS[algo][1] else sys.executable
        with open(Path("out") / f"{name}.log", "w") as log:
            started.append((name, subprocess.Popen([python, "-m", "f1sim.rl.train", *arguments], stdout=log,
                                                   stderr=subprocess.STDOUT, env=env,
                                                   creationflags=BELOW_NORMAL)))
    return [name for name, process in started if process.wait() != 0]


def stage_jobs(stage: str, algos: list[str], seeds: list[int] | None = None, runs: Path = RUNS) -> tuple[list[list[str]], list[str]]:
    """Build final-stage jobs for each algorithm and seed, preserving `{stage}_{algo}` for seed 0."""
    jobs, missing_names = [], []
    for seed in seeds or [0]:
        for algo in algos:
            name = f"{stage}_{algo}" if seed == 0 else f"{stage}_{algo}_s{seed}"
            try:
                extra = [*EXPERIMENTS[stage], *(["--seed", str(seed)] if seed != 0 else [])]
                jobs.append(job(algo, winner(algo, runs), name, "final", FINAL_EVALUATIONS, extra))
            except FileNotFoundError as missing:
                print(missing, flush=True)
                missing_names.append(name)
    return jobs, missing_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=["tuning", *EXPERIMENTS], metavar="STAGE")
    parser.add_argument("--algos", nargs="+", choices=list(ALGORITHMS), default=list(ALGORITHMS), metavar="ALGO")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="random seeds for final stages")
    parser.add_argument("--gpu-python", help="Python with CUDA, for the algorithms that use the graphics card")
    args = parser.parse_args()
    Path("out").mkdir(exist_ok=True)
    failed = []
    for stage in args.stages:
        print("start", stage, flush=True)
        if stage == "tuning":
            for jobs in rounds(args.algos):
                failed += train_side_by_side(jobs, args.gpu_python)
            for algo in args.algos:
                failed += _choose(algo)
            continue
        jobs, missing = stage_jobs(stage, args.algos, args.seeds)
        failed += missing
        free = free_memory_gb() + page_file_growth_gb(shutil.disk_usage(Path.home().anchor).free / 1024**3)
        planned = groups(jobs, free)
        print(f"{free:.1f} GB can be used: {' then '.join(str(len(g)) for g in planned)} side by side", flush=True)
        for group in planned:
            failed += train_side_by_side(group, args.gpu_python)
    if failed:
        raise SystemExit(f"these did not finish: {', '.join(failed)}; see out/<name>.log")


def _choose(algo: str) -> list[str]:
    """Report the round and keep only the chosen variant's models. Returns what is missing."""
    try:
        found, chosen = scores(algo), winner(algo)
    except FileNotFoundError as missing:
        print(missing, flush=True)
        return [f"tuning of {algo}"]
    print(algo, {v: round(s, 3) for v, s in found.items()}, "->", chosen, flush=True)
    for variant in VARIANTS[algo]:
        if variant != chosen:
            forget_models(RUNS / run_name(algo, variant))
    return []


if __name__ == "__main__":
    main()
