"""Overtakes and safety cars, read from the times at which cars cross the line. The same code reads real and simulated races.

Real: data/local/openf1/<circuit>/race.json (kept on this computer only). Ours: files that tools/race_event_log.py wrote. One race is one
draw, so compare many seeds before you believe a change.

A place that changed hands between two crossings of the line on the road, neither car in the pits, counts as one overtake; two that cancel
out within a lap are not seen. A lap behind the safety car is one that takes the median car SLOW times its usual lap or more.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from f1sim.validate import REFERENCE

from .figures import figure, missing

BOOKS = REFERENCE.parent / "local" / "openf1"
GREEN, SLOW = 1.12, 1.45     # times the usual lap: up to here green, from here a full lap behind the safety car [E]
OPENING_LAPS = 2             # the start is not overtaking
WET = 0.1                    # share of rainy weather readings above which a race is left out [E]
LIMITS = {"overtakes": 2.0,  # per 100 car-laps [E]
          "safety car": 10.0}  # % [E]
SOURCE = "OpenF1 lap start times of one race per circuit, 2023-2025 [M]"
HOW_TO = "no simulated race given; write some with tools/race_event_log.py and name their folder with --races"


class Crossings(NamedTuple):
    """Rows are laps, columns cars. NaN where a car did not get there."""
    at: np.ndarray       # s, when the lap began
    seconds: np.ndarray  # that it took
    pitted: np.ndarray   # bool, the car was in the pits on that lap


def real_race(circuit: str, folder: Path = BOOKS) -> Crossings | None:
    """None without a file or in rain."""
    file = folder / circuit / "race.json"
    if not file.is_file():
        return None
    book = json.loads(file.read_text(encoding="utf-8"))
    if np.mean([w["rainfall"] > 0 for w in book["weather"]] or [0]) > WET:
        return None
    begun = [(r["driver_number"], r["lap_number"], datetime.fromisoformat(r["date_start"]).timestamp() if r.get("date_start") else np.nan,
              r["lap_duration"] or np.nan) for r in book["laps"]]
    return _table(begun, [(r["driver_number"], r["lap_number"]) for r in book["pits"]])


def our_race(file: Path) -> tuple[str, Crossings]:
    """(circuit, crossings) of a race of tools/race_event_log.py."""
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    head = next((r for r in rows if r.get("kind") == "start"), None)
    laps = [r for r in rows if r.get("kind") == "lap"]
    if head is None or not laps:
        raise ValueError(f"{file} is not a race of tools/race_event_log.py")
    before, stops, pits = {}, {}, []
    for r in laps:
        if r["stops"] > stops.get(r["car"], 0):  # counted when it leaves the box, before or after the line: both laps count as in the pits
            pits += [(r["car"], r["lap"]), (r["car"], r["lap"] - 1)]
        stops[r["car"]] = r["stops"]
        before[r["car"]] = r["t"]
    return head["track"], _table([(r["car"], r["lap"], r["t"] - r["last"], r["last"]) for r in laps], pits)


def _table(begun: list[tuple], pits: list[tuple]) -> Crossings:
    cars, laps = sorted({r[0] for r in begun}), max(r[1] for r in begun)
    at, seconds = np.full((laps, len(cars)), np.nan), np.full((laps, len(cars)), np.nan)
    pitted = np.zeros((laps, len(cars)), dtype=bool)
    for car, lap, start, took in begun:
        if lap >= 1:
            at[lap - 1, cars.index(car)], seconds[lap - 1, cars.index(car)] = start, took
    for car, lap in pits:
        if car in cars and 1 <= lap <= laps:
            pitted[lap - 1, cars.index(car)] = True
    return Crossings(at, seconds, pitted)


def pace(race: Crossings) -> tuple[np.ndarray, float]:
    """(median car's lap time of each lap, usual lap time), s."""
    known = np.isfinite(race.seconds).any(axis=1)
    middle = np.full(len(race.seconds), np.nan)
    middle[known] = np.nanmedian(race.seconds[known], axis=1)
    return middle, float(np.nanmedian(middle))


def overtakes(race: Crossings) -> tuple[int, int]:
    """(places won on the road, car-laps in which it could have happened) on green laps."""
    middle, usual = pace(race)
    won = driven = 0
    for lap in range(OPENING_LAPS, len(race.at) - 1):
        if not middle[lap] <= GREEN * usual:
            continue
        on_road = ~race.pitted[lap] & ~race.pitted[lap - 1] & np.isfinite(race.at[lap]) & np.isfinite(race.at[lap + 1])
        now, then = race.at[lap][on_road], race.at[lap + 1][on_road]
        turned = (now[:, None] < now) & (then[:, None] > then)
        won, driven = won + int(turned.sum()), driven + int(on_road.sum())
    return won, driven


def safety_car_laps(race: Crossings) -> tuple[np.ndarray, list[int]]:
    """(s of every full lap behind it, laps of every period with at least one such lap)."""
    middle, usual = pace(race)
    slow = middle >= SLOW * usual
    late, periods, run = np.nan_to_num(middle) > GREEN * usual, [], []
    for lap in range(1, len(middle) + 1):  # lap 1 is slow by itself
        if lap < len(middle) and late[lap]:
            run.append(lap)
        elif run:
            if slow[run].any():
                periods.append(len(run))
            run = []
    return middle[1:][slow[1:]], periods


def our_races(folder: Path | None) -> dict[str, list[Crossings]]:
    found = {}
    for file in sorted(folder.glob("*.jsonl")) if folder else ():
        circuit, race = our_race(file)
        found.setdefault(circuit, []).append(race)
    return found


def race_figures(circuits: list[str], folder: Path | None = None, books: Path = BOOKS) -> list[dict]:
    """Overtakes per circuit and over all; safety cars over all circuits only, because one race has one or none."""
    from f1sim.validate import real_lap
    ours, out, rates, laps, lengths = our_races(folder), [], [], ([], []), ([], [])
    for circuit in circuits:
        real, mine = real_race(circuit, books), ours.get(circuit, [])
        rate = lambda races: 100 * sum(overtakes(r)[0] for r in races) / max(sum(overtakes(r)[1] for r in races), 1)
        told = {"section": "race", "what": "overtakes per 100 car-laps", "where": circuit, "unit": ""}
        if real is None:
            out.append(missing(*told.values(), "no dry race in data/local/openf1", SOURCE))
        elif not mine:
            out.append(missing(*told.values(), HOW_TO, SOURCE) | {"real": round(rate([real]), 2)})
        else:
            rates.append((rate([real]), rate(mine)))
            out.append(figure(**told, pairs=rates[-1:], limit=LIMITS["overtakes"], resolution=_doubt(real), source=SOURCE, relative=False,
                              note=f"{len(mine)} simulated race{'s' * (len(mine) > 1)}"))
        for side, races in enumerate(([real] if real else [], mine)):
            for race in races:
                seconds, periods = safety_car_laps(race)
                laps[side].extend(seconds / real_lap(circuit).time_s if (REFERENCE / "laps.json").is_file() else ())
                lengths[side].extend(periods)
    out.append(_overall("overtakes per 100 car-laps", "", *zip(*rates), LIMITS["overtakes"], False) if rates else
               missing("race", "overtakes per 100 car-laps", "all circuits", "", HOW_TO, SOURCE))
    out.append(_overall("safety-car lap / fastest real qualifying lap", "", *laps, LIMITS["safety car"], True))
    return out + [_overall("laps of a safety-car period", "laps", *lengths, None, False)]


def _doubt(race: Crossings) -> float:
    """How far one race may be off by chance alone, as counts are (root of the number) [P]."""
    won, driven = overtakes(race)
    return 100 * np.sqrt(max(won, 1)) / max(driven, 1)


def _overall(what: str, unit: str, real, ours, limit, relative: bool) -> dict:
    if not len(real) or not len(ours):
        why = "no safety car in the real races here" if not len(real) else HOW_TO
        return missing("race", what, "all circuits", unit, why, SOURCE) | {"real": round(float(np.mean(real)), 3) if len(real) else None}
    mean = [(float(np.mean(real)), float(np.mean(ours)))]
    spread = float(np.std(real) / np.sqrt(len(real))) * (100 / mean[0][0] if relative else 1)
    return figure("race", what, "all circuits", unit, mean, limit=limit, resolution=spread, source=SOURCE, relative=relative,
                  note=f"mean of {len(real)} real and {len(ours)} of ours")
