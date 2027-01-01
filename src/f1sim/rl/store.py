"""What a training run keeps: one folder per algorithm and stage, with two models updated in place.

    latest.zip      the newest version, replaced at every evaluation
    best.zip        the best version so far, replaced when a better one comes
    progress.jsonl  every evaluation, so that the history survives without a copy of every version
    config.json     the settings it was started with
    broken.json     why it stopped for good before its time was used up, if it did
    manifest.json   where it stands now: steps, minutes, lap times, finished or not
    taken_over.jsonl  when it went on after a cut
    memory.pt       its replay memory, with --keep-in until it is finished
    *_learner.pt    what learning goes on from, for each of the two models: resume.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

MODELS = ("latest.zip", "best.zip", "latest_learner.pt", "best_learner.pt", "latest_driver.npz", "best_driver.npz")
PATIENCE_S = 5.0  # Windows refuses to replace a file that the live window is reading at that moment


def keep_model(model, folder: Path, which: str) -> None:
    """Save as `latest` or `best`, never leaving a half-written file under that name."""
    fresh = Path(folder) / f"{which}_new"
    model.save(fresh)
    replace_file(fresh.with_name(fresh.name + ".zip"), Path(folder) / f"{which}.zip")


def write_manifest(folder: Path, **state) -> None:
    fresh = Path(folder) / "manifest_new.json"
    fresh.write_text(json.dumps(state, indent=2))
    replace_file(fresh, Path(folder) / "manifest.json")


def read_manifest(folder: Path) -> dict:
    path = Path(folder) / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def read_progress(run: Path) -> list[dict]:
    """Evaluations so far. A last line that is still being written is skipped."""
    log = Path(run) / "progress.jsonl"
    rows = []
    for line in log.read_text().splitlines() if log.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def is_finished(folder: Path) -> bool:
    """Used up its time. Runs from before manifests existed left a last.zip at the end."""
    return read_manifest(folder).get("finished", False) or (Path(folder) / "last.zip").exists()


def give_up(folder: Path, reason: str) -> None:
    (Path(folder) / "broken.json").write_text(json.dumps({"reason": reason}))


def why_broken(folder: Path) -> str | None:
    """The reason if this run stopped for good. It counts as a failed seed and is never tried again by itself."""
    path = Path(folder) / "broken.json"
    return json.loads(path.read_text())["reason"] if path.exists() else None


def taken_over(folder: Path) -> list[dict]:
    """Each time that the run went on after a cut: at which step, and whether its replay memory was there."""
    path = Path(folder) / "taken_over.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def newest_model(folder: Path) -> Path | None:
    return next((p for p in (Path(folder) / "latest.zip", Path(folder) / "last.zip") if p.exists()), None)


def forget_models(folder: Path) -> None:
    """Remove the models of a variant that was not chosen. Its settings and results stay."""
    for name in MODELS:
        (Path(folder) / name).unlink(missing_ok=True)


def replace_file(fresh: Path, old: Path) -> None:
    """`fresh` takes the place of `old` in one go, once nobody is reading it."""
    give_up = time.monotonic() + PATIENCE_S
    while True:
        try:
            os.replace(fresh, old)
            return
        except PermissionError:
            if time.monotonic() > give_up:
                raise
            time.sleep(0.05)
