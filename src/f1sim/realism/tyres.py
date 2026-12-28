"""Real 2025 tyres and the simulated ones: what is published or measured, and the same figures from sim/tyre_laps.py.

Printed in full by tools/check_tyres.py, which also says what each comparison can prove; the report takes its tyre figures from here.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from f1sim.car.compounds import compounds_at, for_circuit
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.tyre_laps import EFFORT, RACE_FUEL, race_lap, stint
from f1sim.sim.wearing import matched_engine

from .figures import FAIL, PASS, figure, missing

CAR = CORRECTED

PRESS = "press.pirelli.com/"


class Gap(NamedTuple):
    harder: str
    softer: str
    low: float    # s per lap that the softer one is faster
    high: float
    fitted: bool  # used to choose the grip steps of car/compounds.py; the others only check them
    source: str


GAPS = {
    "Catalunya": (Gap("C1", "C2", 0.9, 1.0, False, PRESS + "a-perfect-start-for-oscar-piastri"),
                  Gap("C2", "C3", 0.6, 0.7, True, PRESS + "a-perfect-start-for-oscar-piastri")),
    "Spielberg": (Gap("C3", "C4", 0.2, 0.2, False, PRESS + "mclaren-gets-off-on-the-right-foot-in-spielberg"),
                  Gap("C4", "C5", 0.5, 0.5, False, PRESS + "mclaren-gets-off-on-the-right-foot-in-spielberg")),
    "Silverstone": (Gap("C3", "C4", 0.5, 0.5, False, PRESS + "ferrari-vs-mclaren-in-the-birthplace-of-f1"),),
    "Monza": (Gap("C3", "C4", 0.2, 0.2, True, PRESS + "excitement-in-prospect-at-monza"),
              Gap("C4", "C5", 0.4, 0.5, True, PRESS + "excitement-in-prospect-at-monza")),
    "YasMarina": (Gap("C3", "C4", 0.2, 0.2, True, PRESS + "advantage-norris-in-practice-for-the-title-showdown"),
                  Gap("C4", "C5", 0.7, 0.8, True, PRESS + "advantage-norris-in-practice-for-the-title-showdown")),
    "Montreal": (Gap("C5", "C6", -0.15, -0.10, False, "pitpass.com/80434; elsewhere Pirelli says about +0.2"),),
}

# Longest stint of the race, laps. Pirelli's race reports on press.pirelli.com, and pitpass.com 79912 to 81341.
STINTS = {
    "Suzuka": {"C1": 38, "C2": 33}, "Jeddah": {"C3": 49, "C4": 29}, "Catalunya": {"C2": 30, "C3": 20}, "Monaco": {"C5": 49},
    "Montreal": {"C4": 57, "C5": 23}, "Spielberg": {"C3": 41, "C4": 33}, "Budapest": {"C3": 55, "C4": 40, "C5": 17},
    "Monza": {"C3": 51, "C4": 46, "C5": 9}, "Baku": {"C4": 49, "C5": 37}, "Singapore": {"C4": 50, "C5": 38},
    "Austin": {"C3": 33, "C4": 23}, "YasMarina": {"C3": 42, "C4": 24},
    # [M] longest of the race of 2025 in the stints of tools/measure_stints.py
    "Imola": {"C5": 34, "C4": 34}, "MexicoCity": {"C5": 37, "C4": 44}, "SaoPaulo": {"C4": 35, "C3": 52},
    "Shanghai": {"C3": 30, "C2": 46}, "Miami": {"C4": 32, "C3": 36}, "Zandvoort": {"C4": 25, "C3": 30, "C2": 53},
}
# Where a compound was reported to drop off, laps (low, high): Pirelli after practice in Spielberg.
CLIFFS = {"Spielberg": {"C5": (7, 8)}}
# s per lap without the effect of fuel (low, high): 95% interval of one driver's race, arxiv.org/abs/2512.00640.
LOSSES = {"Spielberg": {"C3": (0.004, 0.133), "C4": (0.009, 0.120)}}

class Race(NamedTuple):
    year: int
    air: float    # C, mean of the session
    road: float
    loss: dict    # compound: s per lap of age, 95% range, and the age that 90% of its laps stay below
    slicks: tuple | None = None  # soft, medium and hard of that year, where they were not those of 2025


# [M] by tools/measure_stints.py from dry races, compounds with 100 clean laps or more. The factors of car/compounds.py were fitted to
# these by tools/fit_tyre_roads.py. 2023 and 2024 tyres were built differently; their names are taken to be those of 2025.
# Not measured: Melbourne, Silverstone and Spa, which were wet in 2025. Lusail: no set was allowed more than 25 laps, so nobody
# had to save tyres and the losses there are the least sure.
RACES = {
    "Austin": Race(2024, 28, 47, {"C3": (0.047, 0.036, 0.063, 23), "C2": (0.034, 0.020, 0.051, 29)}, (4, 3, 2)),
    "Baku": Race(2023, 25, 41, {"C3": (0.043, 0.039, 0.049, 37)}, (5, 4, 3)),
    "Budapest": Race(2025, 22, 32, {"C4": (0.053, 0.045, 0.063, 29), "C3": (0.042, 0.029, 0.054, 30)}),
    "Catalunya": Race(2024, 24, 41, {"C3": (0.081, 0.067, 0.095, 18), "C2": (0.067, 0.057, 0.078, 21), "C1": (0.064, 0.050, 0.078, 26)}),
    "Imola": Race(2025, 24, 43, {"C5": (0.041, 0.023, 0.071, 25), "C4": (0.058, 0.048, 0.068, 26)}),
    "Jeddah": Race(2025, 29, 38, {"C4": (0.101, 0.075, 0.131, 18), "C3": (0.047, 0.037, 0.056, 29)}),
    "Lusail": Race(2025, 23, 28, {"C2": (0.025, 0.016, 0.033, 21), "C1": (0.010, -0.013, 0.033, 21)}),
    "MexicoCity": Race(2025, 26, 51, {"C5": (0.073, 0.066, 0.081, 25), "C4": (0.058, 0.051, 0.065, 30)}),
    "Miami": Race(2025, 27, 39, {"C4": (0.074, 0.062, 0.085, 21), "C3": (0.062, 0.052, 0.073, 26)}),
    "Monaco": Race(2025, 22, 43, {"C5": (0.031, 0.018, 0.062, 41), "C4": (0.037, 0.019, 0.054, 47)}),
    "Montreal": Race(2025, 24, 49, {"C5": (0.109, 0.088, 0.131, 15), "C4": (0.027, 0.022, 0.032, 40)}),
    "Monza": Race(2025, 27, 43, {"C4": (0.034, 0.028, 0.041, 31), "C3": (0.024, 0.017, 0.031, 36)}),
    "Sakhir": Race(2024, 18, 24, {"C3": (0.133, 0.114, 0.153, 14), "C1": (0.110, 0.102, 0.117, 19)}),
    "SaoPaulo": Race(2025, 17, 31, {"C4": (0.098, 0.085, 0.148, 20), "C3": (0.065, 0.058, 0.071, 29)}),
    "Shanghai": Race(2025, 27, 36, {"C3": (0.081, 0.060, 0.129, 16), "C2": (0.031, 0.024, 0.042, 35)}),
    "Singapore": Race(2025, 29, 34, {"C5": (0.054, 0.020, 0.085, 22), "C4": (0.041, 0.026, 0.053, 30), "C3": (0.072, 0.058, 0.088, 34)}),
    "Spielberg": Race(2025, 30, 49, {"C4": (0.075, 0.063, 0.089, 23), "C3": (0.062, 0.051, 0.074, 27)}),
    "Suzuka": Race(2025, 14, 21, {"C2": (0.052, 0.046, 0.060, 21), "C1": (0.039, 0.030, 0.048, 28)}),
    "YasMarina": Race(2025, 27, 31, {"C4": (0.108, 0.097, 0.121, 18), "C3": (0.053, 0.046, 0.060, 34)}),
    "Zandvoort": Race(2025, 20, 28, {"C4": (0.063, 0.050, 0.078, 20), "C3": (0.059, 0.047, 0.070, 20), "C2": (0.039, 0.033, 0.052, 35)}),
}
# [M] lowest and highest loss over the ways to measure it: fuel figure 30% lower or higher, laps without traffic, no fuel figure
# (the last not in Miami, where the start was damp).
WAYS = {
    "Austin": {"C3": (0.025, 0.070), "C2": (0.013, 0.056)},
    "Baku": {"C3": (0.015, 0.071)},
    "Budapest": {"C4": (0.039, 0.068), "C3": (0.028, 0.055)},
    "Catalunya": {"C3": (0.068, 0.097), "C2": (0.053, 0.084), "C1": (0.049, 0.080)},
    "Imola": {"C5": (0.028, 0.059), "C4": (0.043, 0.075)},
    "Jeddah": {"C4": (0.073, 0.127), "C3": (0.025, 0.070)},
    "Lusail": {"C2": (0.004, 0.046), "C1": (-0.008, 0.029)},
    "MexicoCity": {"C5": (0.058, 0.086), "C4": (0.042, 0.070)},
    "Miami": {"C4": (0.052, 0.096), "C3": (0.040, 0.082)},
    "Monaco": {"C5": (0.020, 0.056), "C4": (0.025, 0.049)},
    "Montreal": {"C5": (0.078, 0.124), "C4": (0.014, 0.042)},
    "Monza": {"C4": (0.013, 0.054), "C3": (0.003, 0.046)},
    "Sakhir": {"C3": (0.110, 0.155), "C1": (0.088, 0.132)},
    "SaoPaulo": {"C4": (0.069, 0.112), "C3": (0.051, 0.078)},
    "Shanghai": {"C3": (0.058, 0.102), "C2": (0.011, 0.053)},
    "Singapore": {"C5": (0.038, 0.090), "C4": (0.025, 0.058), "C3": (0.052, 0.091)},
    "Spielberg": {"C4": (0.062, 0.089), "C3": (0.050, 0.075)},
    "Suzuka": {"C2": (0.029, 0.073), "C1": (0.017, 0.062)},
    "YasMarina": {"C4": (0.093, 0.125), "C3": (0.034, 0.074)},
    "Zandvoort": {"C4": (0.048, 0.087), "C3": (0.045, 0.078), "C2": (0.026, 0.052)},
}
# [M] kg on board on the mean lap that the figures above rest on: the medium of a first stint carries more than the hard after it.
FUEL = {
    "Austin": {"C3": 63, "C2": 39},
    "Baku": {"C3": 41},
    "Budapest": {"C4": 72, "C3": 39},
    "Catalunya": {"C3": 62, "C2": 62, "C1": 24},
    "Imola": {"C5": 66, "C4": 53},
    "Jeddah": {"C4": 66, "C3": 42},
    "Lusail": {"C2": 58, "C1": 24},
    "MexicoCity": {"C5": 51, "C4": 59},
    "Miami": {"C4": 21, "C3": 22},
    "Monaco": {"C5": 38, "C4": 48},
    "Montreal": {"C5": 65, "C4": 56},
    "Monza": {"C4": 68, "C3": 41},
    "Sakhir": {"C3": 66, "C1": 45},
    "SaoPaulo": {"C4": 52, "C3": 45},
    "Shanghai": {"C3": 73, "C2": 43},
    "Singapore": {"C5": 59, "C4": 71, "C3": 36},
    "Spielberg": {"C4": 60, "C3": 40},
    "Suzuka": {"C2": 69, "C1": 37},
    "YasMarina": {"C4": 54, "C3": 49},
    "Zandvoort": {"C4": 50, "C3": 78, "C2": 49},
}
# [M] s per lap that the harder tyre is slower in the race at age FIRST_AGE, with its 95% range. Softer tyres gain less here than in
# practice; only the C1's grip follows these.
RACE_PACE = {
    "Austin": (("C2", "C3", 0.48, 0.21, 0.78),),
    "Baku": (("C3", "C4", 0.04, -0.24, 0.35),),
    "Budapest": (("C3", "C4", 0.14, -0.06, 0.34),),
    "Catalunya": (("C1", "C2", 0.05, -0.24, 0.33), ("C2", "C3", 0.13, -0.02, 0.28),),
    "Imola": (("C4", "C5", 0.06, -0.37, 0.53),),
    "Jeddah": (("C3", "C4", 0.70, 0.16, 1.16),),
    "Lusail": (("C1", "C2", -0.19, -0.45, 0.05),),
    "MexicoCity": (("C4", "C5", 0.43, 0.20, 0.65),),
    "Monaco": (("C4", "C5", -0.31, -1.03, 0.52),),
    "Montreal": (("C4", "C5", 0.64, 0.26, 1.06),),
    "Monza": (("C3", "C4", 0.32, 0.13, 0.52),),
    "Sakhir": (("C1", "C3", 0.08, -0.08, 0.26),),
    "SaoPaulo": (("C3", "C4", 0.19, -0.18, 0.95),),
    "Shanghai": (("C2", "C3", 0.40, 0.20, 0.67),),
    "Singapore": (("C3", "C4", 0.45, 0.04, 0.83), ("C4", "C5", 0.09, -0.56, 0.69),),
    "Spielberg": (("C3", "C4", 0.20, 0.02, 0.38),),
    "Suzuka": (("C1", "C2", 0.10, -0.03, 0.23),),
    "YasMarina": (("C3", "C4", 0.36, 0.14, 0.60),),
    "Zandvoort": (("C2", "C3", 0.19, -0.05, 0.35), ("C3", "C4", 0.15, -0.13, 0.46),),
}
LOSS_LIMIT_S = 0.02    # s per lap, mean size over all tyres: 0.6 s after 30 laps [E]
FIRST_AGE = 3          # as in tools/measure_stints.py

LAPS = 70              # longer than any dry stint of the season
PUSH_EFFORT = 0.94     # of a fast lap in practice, where Pirelli judges the gaps [E]
PUSH_LAPS = 4          # the best of these is the pace of a new tyre, warm from a slow lap out of the pits
WARM = 5               # laps until blankets and first heat are forgotten; degradation is judged from here
SPENT = 2.5            # s slower than on lap WARM: the tyre is finished. About where a stop pays for itself [E]
EARLY = 20             # the loss per lap is the mean from lap WARM to this one


class Row(NamedTuple):
    circuit: str
    compound: str
    pace: float        # s, best of PUSH_LAPS at PUSH_EFFORT
    loss: float        # s per lap, laps WARM to EARLY
    life: int          # laps until SPENT, LAPS if that never came
    front: float       # C, mean surface temperature on lap 10
    rear: float
    worn: float        # s lost to wear at the end of life, as against ...
    aged: float        # ... s lost for good to heat


def rows_of(circuit: str, effort: float = EFFORT, off: bool = False) -> list[Row]:
    car = race_car(CAR, circuit)
    base = matched_engine(car)
    if circuit in RACES and RACES[circuit].year == 2025:  # the stints of STINTS were driven in this weather
        base = replace(base, air_temp=RACES[circuit].air, road_temp=RACES[circuit].road)
    params = base if off else for_circuit(circuit, base)
    return judge(circuit, race_lap(circuit, car, effort), race_lap(circuit, car, PUSH_EFFORT), params)


def judge(circuit: str, lap, fast_lap, params) -> list[Row]:
    run, pace = stint(lap, params, LAPS), fast_lap.seconds(stint(fast_lap, params, PUSH_LAPS, tyre_temp=params.ideal_temp[0]).grip).min(axis=0)
    seconds, out = lap.seconds(run.grip), []
    for slot, compound in enumerate(compounds_at(circuit)):
        t = seconds[:, slot]
        late = np.flatnonzero(t > t[WARM - 1] + SPENT)
        life = int(late[0]) if len(late) else LAPS
        loss = (t[EARLY - 1] - t[WARM - 1]) / (EARLY - WARM)
        per_grip = (lap.seconds(0.95) - lap.seconds(1.0)) / 0.05
        worn = params.wear_grip_loss * run.wear[life - 1, slot] * per_grip
        aged = params.ageing_grip_loss * -np.expm1(-run.aged[life - 1, slot]) * per_grip if params.ageing_rate[slot] else 0.0
        out.append(Row(circuit, compound, float(pace[slot]), float(loss), life, *run.surface[9, slot], worn, aged))
    return out


def race_seconds(circuit: str, effort: float = EFFORT, off: bool = False, road: float | None = None) -> np.ndarray:
    """Lap times (laps, 3) of the tyres of the real race, in its weather and with the fuel each of them carried, up to the oldest
    age measured; as if all had weighed the same, like the real laps. `road`: another factor for the asphalt than that of car/compounds.py."""
    race, car = RACES[circuit], race_car(CAR, circuit)
    base = replace(matched_engine(car), air_temp=race.air, road_temp=race.road)
    params = base if off else for_circuit(circuit, base, race.slicks, road)
    laps, names = int(max(last for *_, last in race.loss.values())) + 1, brought(circuit)
    seconds = np.zeros((laps, 3))
    for slot, compound in enumerate(names):
        lap = _loaded_lap(circuit, effort, FUEL[circuit].get(compound, RACE_FUEL))
        seconds[:, slot] = lap.seconds(stint(lap, params, laps).grip)[:, slot] - lap.seconds(1.0)
    return seconds + _loaded_lap(circuit, effort, RACE_FUEL).seconds(1.0)


@lru_cache(maxsize=8)
def _loaded_lap(circuit: str, effort: float, fuel: float):
    return race_lap(circuit, race_car(CAR, circuit), effort, fuel)


def brought(circuit: str) -> tuple[str, str, str]:
    """Soft, medium and hard of the race that was measured."""
    slicks = RACES[circuit].slicks
    return tuple(f"C{number}" for number in slicks) if slicks else compounds_at(circuit)


def race_losses(circuit: str, seconds: np.ndarray) -> dict[str, float]:
    """s per lap of every measured compound, over the ages of the real race."""
    names, out = brought(circuit), {}
    for compound, (*_, last) in RACES[circuit].loss.items():
        ages = np.arange(FIRST_AGE, int(last) + 1)
        out[compound] = float(np.polyfit(ages, seconds[ages, names.index(compound)], 1)[0])
    return out


def within(value: float, low: float, high: float, slack: float = 0.0) -> str:
    return "ok" if low - slack <= value <= high + slack else "MISS"


# ------------------------------------------------------------------ for the report

SOURCE_LOSS = "OpenF1 races of 2023 to 2025, tools/measure_stints.py [M]; our tyres were fitted to these figures"
SOURCE_LIFE = "longest stint of the race, Pirelli's race reports [R]"
SOURCE_GAP = "Pirelli after practice, press.pirelli.com [R]"
GAP_LIMIT_S = 0.1     # s per lap outside the published range [E]


def tyre_figures(circuit: str) -> list[dict]:
    if circuit not in RACES and circuit not in STINTS and circuit not in GAPS:
        return [missing("tyres", "loss per lap of age", circuit, "s/lap", "no real race here has been measured for tyres", SOURCE_LOSS)]
    out = loss_figures(circuit, race_losses(circuit, race_seconds(circuit))) if circuit in RACES else []
    return out + (row_figures(circuit, rows_of(circuit)) if circuit in STINTS or circuit in GAPS else [])


def loss_figures(circuit: str, ours: dict[str, float]) -> list[dict]:
    """Passes within the range over all ways to measure the real loss."""
    out = []
    for compound, value in ours.items():
        real, low, high, _ = RACES[circuit].loss[compound]
        least, most = WAYS[circuit][compound]
        f = figure("tyres", f"loss per lap of age, {compound}", circuit, "s/lap", [(real, value)], limit=round(max(real - least, most - real), 4),
                   resolution=(high - low) / 2, source=SOURCE_LOSS, relative=False, note=f"real {least:g} to {most:g} over all ways to measure it")
        out.append(f | {"verdict": PASS if within(value, least, most) == "ok" else FAIL})
    return out


def row_figures(circuit: str, rows: list[Row]) -> list[dict]:
    """How long a tyre lasts, and what a softer one is worth. A longest real stint is a lower bound: only a shorter life is a miss."""
    out, pace = [], {row.compound: row.pace for row in rows}
    for row in rows:
        if least := STINTS.get(circuit, {}).get(row.compound):
            out.append(figure("tyres", f"life falls short of the longest stint, {row.compound}", circuit, "laps", [(least, min(row.life, least))],
                              limit=0.0, resolution=None, source=SOURCE_LIFE, relative=False, note=f"ours lasts {row.life}{'+' * (row.life >= LAPS)}"))
    for gap in GAPS.get(circuit, ()):
        ours = pace[gap.harder] - pace[gap.softer]
        nearest = min(max(ours, gap.low), gap.high)
        out.append(figure("tyres", f"pace gap {gap.harder} to {gap.softer}", circuit, "s", [(nearest, ours)], limit=GAP_LIMIT_S, resolution=0.05,
                          source=SOURCE_GAP, relative=False, note=f"real {gap.low:g} to {gap.high:g}{', used in the fit' * gap.fitted}"))
    return out


def loss_overall(figures: list[dict]) -> list[dict]:
    """All measured losses in one figure."""
    pairs = [(f["real"], f["ours"]) for f in figures if f["what"].startswith("loss per lap of age,") and f["real"] is not None]
    if not pairs:
        return []
    return [figure("tyres", "loss per lap of age", "all circuits", "s/lap", pairs, limit=LOSS_LIMIT_S, resolution=0.01, source=SOURCE_LOSS, relative=False)]
