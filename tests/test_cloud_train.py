"""Unit tests for tools/cloud_train.py job planning and dry-run CLI."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cloud_train  # noqa: E402
from f1sim.rl.algorithms import VARIANTS  # noqa: E402
from f1sim.rl.tune import FINAL_EVALUATIONS, RACING_MANY_CIRCUITS, UNSEEN  # noqa: E402


def test_cloud_algos_contains_six_active_and_excludes_crossq() -> None:
    expected = ("ppo", "apprentice", "sac", "tqc", "flashsac", "fasttd3")
    assert cloud_train.CLOUD_ALGOS == expected
    assert len(cloud_train.CLOUD_ALGOS) == 6
    assert "crossq" not in cloud_train.CLOUD_ALGOS


def test_train_tracks_has_twelve_and_excludes_unseen() -> None:
    assert tuple(cloud_train.TRAIN_TRACKS) == tuple(RACING_MANY_CIRCUITS)
    assert len(cloud_train.TRAIN_TRACKS) == 12
    for held_out in UNSEEN:
        assert held_out not in cloud_train.TRAIN_TRACKS
    assert "Silverstone" not in cloud_train.TRAIN_TRACKS
    assert "Suzuka" not in cloud_train.TRAIN_TRACKS


@pytest.mark.parametrize("bad_algo", ["crossq", "unknown_algo"])
def test_refuses_excluded_or_unknown_algo(bad_algo: str) -> None:
    with pytest.raises(ValueError):
        cloud_train.tuning_jobs(algos=(bad_algo,))
    with pytest.raises(ValueError):
        cloud_train.final_jobs(algos=(bad_algo,))
    with pytest.raises(ValueError):
        cloud_train.resource_spec(bad_algo)


@pytest.mark.parametrize("bad_track", ["Silverstone", "Suzuka", "silverstone", "suzuka"])
def test_refuses_held_out_tracks(bad_track: str) -> None:
    tracks = (*cloud_train.TRAIN_TRACKS[:2], bad_track)
    with pytest.raises(ValueError):
        cloud_train.tuning_jobs(tracks=tracks)
    with pytest.raises(ValueError):
        cloud_train.final_jobs(tracks=tracks)


def test_tuning_jobs_creates_thirty_with_required_flags() -> None:
    jobs = cloud_train.tuning_jobs()
    assert len(jobs) == 30
    seen_names = set()
    for job in jobs:
        algo, variant = job["algo"], job["variant"]
        assert algo in cloud_train.CLOUD_ALGOS
        assert variant in VARIANTS[algo]
        assert job["name"] == f"tune_{algo}_{variant}"
        seen_names.add(job["name"])
        args = job["args"]
        for flag in ("--upgraded", "--randomise", "--race-focus", "--decay", "--racing"):
            assert flag in args
        assert args[args.index("--stage") + 1] == "tuning"
        assert args[args.index("--car") + 1] == "f1-2025-calibrated"
        assert args[args.index("--evaluations") + 1] == "15"
        assert args[args.index("--name") + 1] == job["name"]
    assert len(seen_names) == 30


def test_final_jobs_creates_eighteen_and_respects_winners() -> None:
    winners = {
        "ppo": "wide",
        "apprentice": "long",
        "sac": "eager",
        "tqc": "slow",
        "flashsac": "fast",
        "fasttd3": "small_batch",
    }
    jobs = cloud_train.final_jobs(winners=winners, seeds=(0, 1, 2))
    assert len(jobs) == 18
    for job in jobs:
        algo, seed = job["algo"], job["seed"]
        expected_variant = winners[algo]
        assert job["variant"] == expected_variant
        assert job["name"] == f"racing_aggressive_{algo}_s{seed}"
        args = job["args"]
        assert args[args.index("--variant") + 1] == expected_variant
        assert args[args.index("--stage") + 1] == "final"
        assert args[args.index("--seed") + 1] == str(seed)
        assert args[args.index("--evaluations") + 1] == str(FINAL_EVALUATIONS)
        for flag in ("--upgraded", "--randomise", "--race-focus", "--decay", "--racing"):
            assert flag in args


def test_final_jobs_defaults_variant_and_rejects_invalid_winner() -> None:
    jobs = cloud_train.final_jobs(algos=("ppo",), seeds=(0,))
    assert len(jobs) == 1
    assert jobs[0]["variant"] == "default"
    with pytest.raises(ValueError):
        cloud_train.final_jobs(algos=("ppo",), winners={"ppo": "nonexistent"}, seeds=(0,))


@pytest.mark.parametrize(
    ("algo", "expected_gpu", "expected_mem"),
    [
        ("sac", "L4", 24576),
        ("tqc", "L4", 24576),
        ("flashsac", "L4", 24576),
        ("fasttd3", "L4", 24576),
        ("ppo", None, 16384),
        ("apprentice", None, 16384),
    ],
)
def test_resource_spec_assigns_gpu_and_memory(
    algo: str, expected_gpu: str | None, expected_mem: int
) -> None:
    spec = cloud_train.resource_spec(algo)
    assert spec == {"gpu": expected_gpu, "cpu": 16, "memory_mb": expected_mem}


def test_dry_run_cli_lists_all_48_jobs_without_modal() -> None:
    proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "cloud_train.py"), "--dry-run", "--stage", "all"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "48 jobs" in out
    assert "tune_ppo_default" in out
    assert "racing_aggressive_fasttd3_s2" in out
    assert "crossq" not in out.lower() or "excluding crossq" in out.lower()
    assert "modal token new" in out
    assert "modal run tools/cloud_train.py --stage tuning" in out
    assert "modal run tools/cloud_train.py --stage final" in out
    assert "modal volume get f1-rl-runs / runs/cloud_latest" in out
