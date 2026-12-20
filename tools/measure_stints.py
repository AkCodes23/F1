"""What real races say about tyres: seconds lost per lap of tyre age, and pace between compounds.

    .venv/Scripts/python.exe tools/measure_stints.py [--circuit Monza ...]

Reads data/local/openf1/<circuit>/race.json, which is for this computer only: keep its laps out of src, tests and docs. Only
the figures printed here leave it.

  lap time = car and driver + compound + loss of that compound x age of the tyre - fuel x lap number

Fuel and age grow together within a stint, so fuel is not fitted but taken from a published figure: 0.033 s per kg and 1.667 kg
per lap in Catalunya (TUMFTM race-simulation, 2019), in proportion to lap time and to the 110 kg of a race elsewhere [E].
What is called loss is therefore what a driver shows: he spares his tyres, and the track gains grip, which both hide some of it.
Left out: the first laps, in and out laps, laps on which the whole field was slow (safety car, rain) and single slow laps.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "local" / "openf1"
SLICKS = ("SOFT", "MEDIUM", "HARD")
FUEL_KG, SECONDS_PER_KG, FUEL_LAP_S = 110.0, 0.033, 80.0  # the last: a race lap of Catalunya, where the figure holds
FIRST_LAPS = 3            # dropped at the start: the field is still together
FIRST_AGE = 3             # laps until a tyre has its temperature
SLOW_FIELD = 1.03         # a lap on which the median car is this much slower than usual: safety car or rain
SLOW_LAP_S = 1.5          # over the median of its own stint: a mistake, a fight or a blue flag
LEAST_LAPS = 6            # clean laps that a stint needs
CLEAR_S = 2.0             # behind the next car over the line, for laps without traffic
DRAWS = 300
FUEL_DOUBT = 0.3          # share by which the fuel figure may be wrong: load, consumption and s per kg of each circuit are unknown [E]


class Laps(NamedTuple):
    """One entry per lap. `time` is corrected for fuel."""
    time: np.ndarray
    lap: np.ndarray
    age: np.ndarray
    car: np.ndarray
    stint: np.ndarray
    kind: np.ndarray


class Figure(NamedTuple):
    value: float
    low: float    # 95% range, by drawing whole cars again
    high: float


class Found(NamedTuple):
    loss: dict
    pace: dict    # s against the mean compound, at age FIRST_AGE, one array of draws (the first is the estimate) each
    laps: dict    # clean laps of each compound
    oldest: dict  # age that 90% of them stay below

    def gap(self, harder: str, softer: str) -> Figure:
        return _figure(self.pace[harder] - self.pace[softer])


def fuel_per_lap(race: dict) -> float:
    """Seconds that a lap gets faster because of the fuel burnt on the one before."""
    times = np.array([row["lap_duration"] for row in race["laps"] if row["lap_duration"]], dtype=float)
    laps = max(row["lap_number"] for row in race["laps"])
    return SECONDS_PER_KG * float(np.median(times)) / FUEL_LAP_S * FUEL_KG / laps


def clean_laps(race: dict, fuel: float, clear_s: float = 0.0) -> Laps:
    rows = [row for row in race["laps"] if row["lap_duration"]]
    car, lap, time = (np.array([row[k] for row in rows], dtype=float) for k in ("driver_number", "lap_number", "lap_duration"))
    stint, kind, age = _tyres_of(race["stints"], car, lap)
    stops = {(row["driver_number"], row["lap_number"]) for row in race["pits"]}
    keep = np.array([(c, n) not in stops and (c, n - 1) not in stops for c, n in zip(car, lap)])
    keep &= ~np.array([bool(row.get("is_pit_out_lap")) for row in rows]) & ~_slow_field(lap, time)
    keep &= np.isin(kind, SLICKS) & (lap > FIRST_LAPS) & (age >= FIRST_AGE)
    if clear_s:
        keep &= _gap_ahead(rows) > clear_s
    time = time + fuel * lap
    for one in np.unique(stint[keep]):
        mine = keep & (stint == one)
        keep[mine] = time[mine] < np.median(time[mine]) + SLOW_LAP_S
        if np.count_nonzero(keep & (stint == one)) < LEAST_LAPS:
            keep[stint == one] = False
    return Laps(*(column[keep] for column in (time, lap, age, car, stint, kind)))


def _tyres_of(stints: list[dict], car, lap):
    number, kind, age = np.full(len(car), -1), np.full(len(car), "", dtype="U12"), np.full(len(car), -1.0)
    for i, s in enumerate(stints):
        if s["lap_start"] is None or s["lap_end"] is None:
            continue
        on = (car == s["driver_number"]) & (lap >= s["lap_start"]) & (lap <= s["lap_end"])
        number[on], kind[on] = i, s["compound"] or ""
        age[on] = lap[on] - s["lap_start"] + (s["tyre_age_at_start"] or 0)
    return number, kind, age


def _slow_field(lap, time) -> np.ndarray:
    """Laps of a slow field, and the one after each."""
    numbers = np.unique(lap)
    middle = np.array([np.median(time[lap == n]) for n in numbers])
    slow = numbers[middle > SLOW_FIELD * np.median(middle)]
    return np.isin(lap, slow) | np.isin(lap - 1, slow)


def _gap_ahead(rows: list[dict]) -> np.ndarray:
    """Seconds since another car began a lap, for every lap."""
    at = np.array([datetime.fromisoformat(row["date_start"]).timestamp() if row.get("date_start") else np.nan for row in rows])
    order = np.argsort(at)  # NaN last
    gap = np.full(len(at), np.nan)
    gap[order[1:]] = np.diff(at[order])
    gap[order[0]] = np.inf
    return np.nan_to_num(gap, nan=0.0, posinf=1e9)


def measure(race: dict, fuel: float | None = None, clear_s: float = 0.0) -> Found:
    laps = clean_laps(race, fuel_per_lap(race) if fuel is None else fuel, clear_s)
    kinds = [k for k in SLICKS if np.any(laps.kind == k)]
    cars, rng = np.unique(laps.car), np.random.default_rng(0)
    draws = [cars] + [rng.choice(cars, len(cars)) for _ in range(DRAWS)]
    slopes = np.array([_slopes(laps, kinds, _weights(laps.car, cars, d)) for d in draws])
    paces = np.array([_paces(laps, kinds, s, _weights(laps.car, cars, d)) for s, d in zip(slopes, draws)])
    return Found({k: _figure(slopes[:, i]) for i, k in enumerate(kinds)}, {k: paces[:, i] for i, k in enumerate(kinds)},
                 {k: int(np.sum(laps.kind == k)) for k in kinds}, {k: float(np.quantile(laps.age[laps.kind == k], 0.9)) for k in kinds})


def free_trend(race: dict) -> tuple[dict, float]:
    """Loss of each compound, and how much faster each lap of the race is, with no figure for fuel at all.

    The trend is fuel and the grip that the track gains together. Only drivers who stopped tell it apart from the age of a tyre,
    so it leans on compounds having one pace all race: a check of the fuel figure, not a better one.
    """
    laps = clean_laps(race, 0.0)
    kinds, cars = [k for k in SLICKS if np.any(laps.kind == k)], np.unique(laps.car)
    columns = [laps.car == c for c in cars] + [laps.kind == k for k in kinds[1:]] + [(laps.kind == k) * laps.age for k in kinds]
    found = np.linalg.lstsq(np.column_stack([*columns, laps.lap]).astype(float), laps.time, rcond=None)[0]
    return dict(zip(kinds, (float(x) for x in found[-1 - len(kinds):-1]))), -float(found[-1])


def spread(race: dict, fuel: float | None = None) -> dict[str, tuple[float, float]]:
    """Lowest and highest loss over the ways to measure it. The 95% range of `measure` knows only which cars were drawn."""
    fuel = fuel_per_lap(race) if fuel is None else fuel
    ways = [measure(race, share * fuel).loss for share in (1 - FUEL_DOUBT, 1.0, 1 + FUEL_DOUBT)]
    ways = [{k: f.value for k, f in way.items()} for way in ways]
    ways += [{k: f.value for k, f in measure(race, fuel, CLEAR_S).loss.items()}, free_trend(race)[0]]
    found = {}
    for kind in ways[1]:
        values = [way[kind] for way in ways if np.isfinite(way.get(kind, np.nan))]
        found[kind] = (min(values), max(values))
    return found


def _weights(car, cars, drawn) -> np.ndarray:
    return np.array([np.sum(drawn == c) for c in cars], dtype=float)[np.searchsorted(cars, car)]


def _slopes(laps: Laps, kinds, weight) -> list[float]:
    """Loss per lap within stints: whatever differs between stints cannot touch it."""
    out = []
    for kind in kinds:
        on = (laps.kind == kind) & (weight > 0)
        up = down = 0.0
        for one in np.unique(laps.stint[on]):
            mine = on & (laps.stint == one)
            age = laps.age[mine] - laps.age[mine].mean()
            up, down = up + weight[mine][0] * age @ laps.time[mine], down + weight[mine][0] * age @ age
        out.append(up / down if down else np.nan)
    return out


def _paces(laps: Laps, kinds, slopes, weight) -> np.ndarray:
    """Compounds against each other in the hands of the same driver, as new."""
    loss = np.nan_to_num(np.array(slopes))[[kinds.index(k) for k in laps.kind]]
    left = laps.time - loss * (laps.age - FIRST_AGE)
    cars = np.unique(laps.car)
    columns = np.column_stack([laps.car[:, None] == cars, *(laps.kind == k for k in kinds)]).astype(float)
    root = np.sqrt(weight)
    pace = np.linalg.lstsq(columns * root[:, None], left * root, rcond=None)[0][len(cars):]
    return pace - pace.mean()


def _figure(draws) -> Figure:
    return Figure(float(draws[0]), *(float(q) for q in np.nanquantile(draws[1:], (0.025, 0.975))))


def weather_of(race: dict) -> tuple[float, float, float]:
    """Mean air and road temperature (C) and the share of rainy readings."""
    return tuple(float(np.mean([row[k] for row in race["weather"]])) for k in ("air_temperature", "track_temperature", "rainfall"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", nargs="+", default=sorted(f.parent.name for f in DATA.glob("*/race.json")))
    for name in parser.parse_args().circuit:
        race = json.loads((DATA / name / "race.json").read_text(encoding="utf-8"))
        air, road, rain = weather_of(race)
        found, alone, ways = measure(race), measure(race, clear_s=CLEAR_S), spread(race)
        print(f"\n{name} {race['date_start'][:4]}: air {air:.0f} C, road {road:.0f} C, rain {rain:.0%}, fuel {fuel_per_lap(race):.3f} s/lap, "
              f"free trend {free_trend(race)[1]:.3f}")
        for kind, loss in found.loss.items():
            free = alone.loss.get(kind)
            clear = f"{free.value:6.3f} from {alone.laps[kind]} laps" if free else "none"
            print(f"  {kind:6} loses {loss.value:6.3f} s/lap ({loss.low:.3f}..{loss.high:.3f}) from {found.laps[kind]:4} laps"
                  f" up to age {found.oldest[kind]:.0f}; without traffic {clear}; over all ways {ways[kind][0]:.3f}..{ways[kind][1]:.3f}")
        for harder, softer in (("HARD", "MEDIUM"), ("MEDIUM", "SOFT")):
            if harder in found.pace and softer in found.pace:
                gap = found.gap(harder, softer)
                print(f"  {softer} faster than {harder} by {gap.value:.2f} s ({gap.low:.2f}..{gap.high:.2f})")


if __name__ == "__main__":
    main()
