"""Plan and launch F1-RL cloud tuning and multi-seed training on Modal.

Usage:
    modal token new
    python tools/cloud_train.py --dry-run --stage all
    modal run tools/cloud_train.py --stage tuning
    modal run tools/cloud_train.py --stage final
    modal volume get f1-rl-runs / runs/cloud_latest
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1sim.rl.algorithms import VARIANTS  # noqa: E402
from f1sim.rl.tune import RACING_MANY_CIRCUITS, UNSEEN  # noqa: E402

CLOUD_ALGOS: tuple[str, ...] = ("ppo", "apprentice", "sac", "tqc", "flashsac", "fasttd3")
GPU_ALGOS: frozenset[str] = frozenset({"sac", "tqc", "flashsac", "fasttd3"})
CPU_ALGOS: frozenset[str] = frozenset({"ppo", "apprentice"})
EXCLUDED_ALGOS: frozenset[str] = frozenset({"crossq"})
TRAIN_TRACKS: tuple[str, ...] = tuple(RACING_MANY_CIRCUITS)
UNSEEN_LOWER: frozenset[str] = frozenset(name.lower() for name in UNSEEN)

DEFAULT_CAR = "f1-2025-calibrated"
DEFAULT_FINAL_STAGE = "racing_aggressive"
TUNING_EVALUATIONS = 15
FINAL_EVALUATIONS = 40
DEFAULT_PROCESSES = 8
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
JOB_TIMEOUT_SECONDS = 3600

GPU_SPEC: dict[str, Any] = {"gpu": "L4", "cpu": 16, "memory_mb": 24576}
CPU_SPEC: dict[str, Any] = {"gpu": None, "cpu": 16, "memory_mb": 16384}

APP_NAME = "f1-rl-cloud-train"
VOLUME_NAME = "f1-rl-runs"
VOLUME_MOUNT = "/runs"
REMOTE_APP_DIR = "/app"
REMOTE_DEPS: tuple[str, ...] = (
    "numpy>=2.0", "scipy>=1.14", "numba>=0.68", "gymnasium>=1.0",
    "stable-baselines3>=2.9", "sb3-contrib>=2.9", "torch>=2.8",
)
DATA_IGNORE: tuple[str, ...] = ("reference", "local", "cache", "__pycache__")
SRC_IGNORE: tuple[str, ...] = ("__pycache__", "*.pyc")

USAGE_COMMANDS: tuple[str, ...] = (
    "modal token new",
    "python tools/cloud_train.py --dry-run --stage all",
    "modal run tools/cloud_train.py --stage tuning",
    "modal run tools/cloud_train.py --stage final",
    "modal volume get f1-rl-runs / runs/cloud_latest",
)


def _validate_algos(algos: Sequence[str]) -> tuple[str, ...]:
    if not algos:
        raise ValueError("at least one algorithm must be specified")
    validated = []
    for algo in algos:
        if algo in EXCLUDED_ALGOS:
            raise ValueError(f"algorithm {algo!r} is excluded from cloud runs")
        if algo not in CLOUD_ALGOS:
            raise ValueError(f"unknown or unsupported cloud algorithm: {algo!r}")
        validated.append(algo)
    return tuple(validated)


def _validate_tracks(tracks: Sequence[str]) -> tuple[str, ...]:
    if not tracks:
        raise ValueError("at least one training track must be specified")
    for track in tracks:
        if track.lower() in UNSEEN_LOWER:
            raise ValueError(f"track {track!r} is held out for evaluation and cannot be trained on")
    return tuple(tracks)


def _validate_processes(processes: int) -> int:
    if processes < 1:
        raise ValueError(f"processes must be >= 1, got {processes}")
    return processes


def resource_spec(algo: str) -> dict[str, Any]:
    """Return Modal compute allocation for an active cloud algorithm."""
    _validate_algos((algo,))
    spec = GPU_SPEC if algo in GPU_ALGOS else CPU_SPEC
    return dict(spec)


def _build_job(
    name: str, algo: str, variant: str, train_stage: str,
    seed: int, evaluations: int, tracks: tuple[str, ...], processes: int,
) -> dict[str, Any]:
    if variant not in VARIANTS[algo]:
        raise ValueError(f"invalid variant {variant!r} for {algo!r}; expected {list(VARIANTS[algo])}")
    args = [
        "--algo", algo, "--variant", variant, "--stage", train_stage,
        "--racing", "--upgraded", "--randomise", "--race-focus", "--decay",
        "--car", DEFAULT_CAR, "--tracks", *tracks,
        "--processes", str(processes), "--evaluations", str(evaluations),
        "--seed", str(seed), "--name", name,
    ]
    return {"name": name, "algo": algo, "variant": variant, "stage": train_stage,
            "seed": seed, "resources": resource_spec(algo), "args": args}


def tuning_jobs(
    algos: Sequence[str] = CLOUD_ALGOS,
    tracks: Sequence[str] = TRAIN_TRACKS,
    processes: int = DEFAULT_PROCESSES,
) -> list[dict[str, Any]]:
    """Build 15-minute tuning jobs for all 5 variants of each active algorithm."""
    valid_algos = _validate_algos(algos)
    valid_tracks = _validate_tracks(tracks)
    valid_procs = _validate_processes(processes)
    jobs: list[dict[str, Any]] = []
    for algo in valid_algos:
        for variant in VARIANTS[algo]:
            name = f"tune_{algo}_{variant}"
            jobs.append(_build_job(name, algo, variant, "tuning", 0, TUNING_EVALUATIONS, valid_tracks, valid_procs))
    return jobs


def final_jobs(
    algos: Sequence[str] = CLOUD_ALGOS,
    winners: Mapping[str, str] | None = None,
    stage: str = DEFAULT_FINAL_STAGE,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    tracks: Sequence[str] = TRAIN_TRACKS,
    processes: int = DEFAULT_PROCESSES,
) -> list[dict[str, Any]]:
    """Build 40-minute multi-seed final jobs using each algorithm's winning variant."""
    valid_algos = _validate_algos(algos)
    valid_tracks = _validate_tracks(tracks)
    valid_procs = _validate_processes(processes)
    if not seeds:
        raise ValueError("at least one seed must be specified")
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for algo in valid_algos:
            variant = (winners or {}).get(algo, "default")
            name = f"{stage}_{algo}_s{seed}"
            jobs.append(_build_job(name, algo, variant, "final", int(seed), FINAL_EVALUATIONS, valid_tracks, valid_procs))
    return jobs


def plan_jobs(
    stage: str,
    algos: Sequence[str] = CLOUD_ALGOS,
    winners: Mapping[str, str] | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    tracks: Sequence[str] = TRAIN_TRACKS,
    processes: int = DEFAULT_PROCESSES,
) -> list[dict[str, Any]]:
    """Return planned jobs for `tuning`, `final`, `all`, or `pull`."""
    if stage == "tuning":
        return tuning_jobs(algos=algos, tracks=tracks, processes=processes)
    if stage == "final":
        return final_jobs(algos=algos, winners=winners, seeds=seeds, tracks=tracks, processes=processes)
    if stage == "all":
        return [
            *tuning_jobs(algos=algos, tracks=tracks, processes=processes),
            *final_jobs(algos=algos, winners=winners, seeds=seeds, tracks=tracks, processes=processes),
        ]
    if stage == "pull":
        return []
    raise ValueError(f"unsupported stage: {stage!r}")


def format_dry_run(jobs: Sequence[dict[str, Any]]) -> str:
    """Format a concise summary table of planned cloud jobs and exact CLI args."""
    lines = [
        f"Cloud plan: {len(jobs)} jobs (excluding crossq; held-out tracks: {', '.join(UNSEEN)})",
        f"{'NAME':<32} {'ALGO':<11} {'VARIANT':<12} {'RESOURCES':<18} COMMAND",
    ]
    for job in jobs:
        res = job["resources"]
        gpu = res["gpu"] or "CPU"
        ram_gb = res["memory_mb"] // 1024
        res_label = f"{gpu}/{res['cpu']}c/{ram_gb}G"
        cmd = "python -m f1sim.rl.train " + " ".join(job["args"])
        lines.append(f"{job['name']:<32} {job['algo']:<11} {job['variant']:<12} {res_label:<18} {cmd}")
    return "\n".join(lines)


def format_commands() -> str:
    """Return the exact operator commands for auth, dry-run, launch, and pull."""
    return "Commands:\n" + "\n".join(f"  {cmd}" for cmd in USAGE_COMMANDS)


def _load_modal() -> Any:
    try:
        import modal
    except ImportError as exc:
        raise RuntimeError(
            "Modal is not installed in this Python environment. Install it and run `modal token new` first."
        ) from exc
    return modal


def _modal_image(modal: Any) -> Any:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*REMOTE_DEPS)
        .env({"PYTHONPATH": f"{REMOTE_APP_DIR}/src"})
        .add_local_dir(str(SRC_DIR), remote_path=f"{REMOTE_APP_DIR}/src", ignore=list(SRC_IGNORE))
        .add_local_dir(str(REPO_ROOT / "data"), remote_path=f"{REMOTE_APP_DIR}/data", ignore=list(DATA_IGNORE))
    )


def _is_remote_finished(run_dir: Path) -> bool:
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        return False
    return bool(json.loads(manifest.read_text()).get("finished"))


def _execute_remote_job(job: dict[str, Any], volume: Any) -> dict[str, Any]:
    name = job["name"]
    runs_link = Path(REMOTE_APP_DIR) / "runs"
    if not runs_link.exists():
        runs_link.symlink_to(VOLUME_MOUNT)
    run_dir = Path(VOLUME_MOUNT) / name
    if _is_remote_finished(run_dir):
        print(json.dumps({"event": "job_skipped", "name": name, "reason": "already_finished"}), flush=True)
        return {"name": name, "status": "skipped", "returncode": 0, "duration_s": 0.0}
    env = os.environ | {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "f1sim.rl.train", *job["args"]]
    started = time.perf_counter()
    print(json.dumps({"event": "job_start", "name": name, "algo": job["algo"], "cmd": cmd}), flush=True)
    proc = subprocess.run(cmd, cwd=REMOTE_APP_DIR, env=env, check=False)
    duration_s = round(time.perf_counter() - started, 2)
    volume.commit()
    status = "ok" if proc.returncode == 0 else "failed"
    print(json.dumps({"event": "job_end", "name": name, "status": status, "rc": proc.returncode, "s": duration_s}), flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"cloud job {name!r} failed with exit code {proc.returncode}")
    return {"name": name, "status": status, "returncode": proc.returncode, "duration_s": duration_s}


def build_modal_app(modal: Any | None = None) -> tuple[Any, Any, Any]:
    """Create the Modal App and GPU/CPU worker functions lazily."""
    mod = modal or _load_modal()
    app = mod.App(APP_NAME)
    volume = mod.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = _modal_image(mod)

    @app.function(image=image, volumes={VOLUME_MOUNT: volume}, timeout=JOB_TIMEOUT_SECONDS,
                  gpu=GPU_SPEC["gpu"], cpu=GPU_SPEC["cpu"], memory=GPU_SPEC["memory_mb"])
    def run_gpu_job(job: dict[str, Any]) -> dict[str, Any]:
        return _execute_remote_job(job, volume)

    @app.function(image=image, volumes={VOLUME_MOUNT: volume}, timeout=JOB_TIMEOUT_SECONDS,
                  gpu=CPU_SPEC["gpu"], cpu=CPU_SPEC["cpu"], memory=CPU_SPEC["memory_mb"])
    def run_cpu_job(job: dict[str, Any]) -> dict[str, Any]:
        return _execute_remote_job(job, volume)

    return app, run_gpu_job, run_cpu_job


def _dispatch_jobs(jobs: Sequence[dict[str, Any]], run_gpu: Any, run_cpu: Any) -> list[dict[str, Any]]:
    handles = [(run_gpu if job["resources"]["gpu"] else run_cpu).spawn(job) for job in jobs]
    return [handle.get() for handle in handles]


def _load_winners(winners_json: str | None) -> dict[str, str] | None:
    if not winners_json:
        return None
    data = json.loads(Path(winners_json).read_text())
    if not isinstance(data, dict):
        raise ValueError("--winners-json must contain a JSON object mapping algo -> variant")
    return {str(k): str(v) for k, v in data.items()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan and launch F1-RL jobs on Modal.")
    parser.add_argument("--stage", choices=("tuning", "final", "all", "pull"), default="all")
    parser.add_argument("--algos", nargs="+", choices=CLOUD_ALGOS, default=list(CLOUD_ALGOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--processes", type=int, default=DEFAULT_PROCESSES)
    parser.add_argument("--winners-json", help="optional JSON mapping algo -> winning variant for final runs")
    parser.add_argument("--dry-run", action="store_true", help="print planned jobs and commands without Modal auth")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    winners = _load_winners(args.winners_json)
    jobs = plan_jobs(args.stage, algos=args.algos, winners=winners, seeds=args.seeds, processes=args.processes)
    if args.dry_run or args.stage == "pull":
        if jobs:
            print(format_dry_run(jobs))
        print(format_commands())
        return 0
    app, run_gpu, run_cpu = build_modal_app()
    with app.run():
        results = _dispatch_jobs(jobs, run_gpu, run_cpu)
    print(json.dumps({"event": "stage_complete", "stage": args.stage, "count": len(results), "results": results}))
    return 0


if "modal" in sys.modules:
    app, _modal_gpu_job, _modal_cpu_job = build_modal_app(sys.modules["modal"])

    @app.local_entrypoint()
    def modal_main(stage: str = "tuning", algos: str = "", seeds: str = "0,1,2", processes: int = DEFAULT_PROCESSES) -> None:
        chosen_algos = tuple(a.strip() for a in algos.split(",") if a.strip()) or CLOUD_ALGOS
        chosen_seeds = tuple(int(s.strip()) for s in seeds.split(",") if s.strip()) or DEFAULT_SEEDS
        jobs = plan_jobs(stage, algos=chosen_algos, seeds=chosen_seeds, processes=processes)
        if not jobs:
            print(format_commands())
            return
        results = _dispatch_jobs(jobs, _modal_gpu_job, _modal_cpu_job)
        print(json.dumps({"event": "stage_complete", "stage": stage, "count": len(results), "results": results}))


if __name__ == "__main__":
    raise SystemExit(main())
