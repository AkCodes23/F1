"""Every pit stop of a race as a table: one line for each, with what every wheel took."""
from __future__ import annotations

import csv
from pathlib import Path

from f1sim.car.condition_params import COMPOUNDS

from .pit_crew import WHEELS

_NAMES = {number: name for name, number in COMPOUNDS.items()}


def _line(record, names) -> dict[str, object]:
    work, s = record.work, lambda value: round(float(value), 3)
    line = {"driver": names[record.car], "car": record.car, "lap": record.lap, "old_tyres": _NAMES[record.old], "laps_on_them": record.age,
            "new_tyres": _NAMES[record.new], "lane_s": s(record.lane), "standing_s": s(record.stand), "penalty_s": s(record.penalty),
            "behind_team_mate_s": s(record.queued), "held_for_traffic_s": s(record.held), "unsafe_release": record.unsafe,
            "over_limit_kmh": s(record.over_kmh), "fault": work.fault, "fault_at": WHEELS[work.corner] if work.corner >= 0 else "",
            "new_nose": work.nose, "slowest_wheel": WHEELS[work.slowest], "jacks_up_s": s(work.jacks_up)}
    for name, wheel in zip(WHEELS, work.wheels):
        line |= {f"{name.replace(' ', '_')}_{step}_s": s(value) for step, value in wheel._asdict().items()}
    return line | {"jacks_down_s": s(work.drop), "green_light_s": s(work.green)}


def write_stops(path: Path, records, names: list[str]) -> None:
    """Write all stops so far; an older file of this race is replaced."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_line(record, names) for record in records]
    with path.open("w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, list(lines[0]))
        table.writeheader()
        table.writerows(lines)


def in_words(record, name: str) -> str:
    work = record.work
    text = f"{name}, lap {record.lap}: {record.stand:.1f} s, "
    text += work.fault if work.fault else f"slowest {WHEELS[work.slowest]}"
    return text + (f", {record.held:.1f} s held for traffic" if record.held > 0.3 else "")
