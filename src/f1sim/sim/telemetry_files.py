"""Telemetry written to disk while the simulation runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class LogFiles:
    """car<N>.csv (one row per step), events.jsonl and channels.json, which explains the columns."""

    def __init__(self, folder: Path, n_cars: int, labels, listed: tuple):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        about = {"cars": list(labels or [f"car {c + 1}" for c in range(n_cars)]),
                 "channels": {ch.name: {"unit": ch.unit, "group": ch.group, "about": ch.about} for ch in listed if ch.modelled},
                 "not_modelled": {ch.name: {"unit": ch.unit, "group": ch.group, "about": ch.about}
                                  for ch in listed if not ch.modelled}}
        (folder / "channels.json").write_text(json.dumps(about, indent=2))
        self._cars = [open(folder / f"car{c + 1}.csv", "w", newline="") for c in range(n_cars)]
        self._writers = [csv.writer(f) for f in self._cars]
        for writer in self._writers:
            writer.writerow([ch.name for ch in listed if ch.modelled])
        self._events = open(folder / "events.jsonl", "w")

    def row(self, c: int, values: np.ndarray) -> None:
        self._writers[c].writerow(["" if np.isnan(x) else f"{x:.4f}".rstrip("0").rstrip(".") for x in values])

    def event(self, entry: dict) -> None:
        self._events.write(json.dumps(entry) + "\n")
        self._events.flush()

    def close(self) -> None:
        for f in (*self._cars, self._events):
            f.close()
