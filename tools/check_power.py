"""Power at the rear wheels at full throttle on straights: real qualifying and race laps against the car of the races.

    PYTHONPATH=src python tools/check_power.py                      the fit and the check circuits
    PYTHONPATH=src python tools/check_power.py --circuits Spa Baku  others
    PYTHONPATH=src python tools/check_power.py --real               the real laps only
    PYTHONPATH=src python tools/check_power.py --pull               acceleration by speed: flat peak against engine_map.py

Needs data/local/openf1 (tools/fetch_more_laps.py), which stays on this computer. Speed, throttle, gear and flap are real;
positions are used for one thing only: where along the lap a car is, for the slope. Never for a line.

Real power = (mass x (acceleration + pull of the hill) + rolling + drag) x speed. Every car keeps one drag of its own for
qualifying and race, found together with one power level of all cars, so wings do not count as power. Fuel at the stop is
estimated [E], and cars in traffic have less drag than assumed: both make race power uncertain by about 10 kW.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import savgol_filter

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, MEASURED_GEARS
from f1sim.sim.dynamics import FULL_POWER_RPM
from f1sim.sim.engine_map import ENGINE_SHARE, EngineMap
from f1sim.track.road import load_road
from f1sim.validate import FITTED_ON
from f1sim.validate_car import CHECK, STRAIGHT_G
from f1sim.validate_traces import lay_on_road

LOCAL = Path(__file__).resolve().parents[1] / "data" / "local" / "openf1"
STEP_S, FULL, SMOOTH, LEAST_V, LONGEST_GAP_S = 0.1, 98.0, 7, 40.0, 0.8
SINCE_S = (0, 2, 4, 6, 9, 30)          # s after the throttle was opened
SPEEDS_KMH = (160, 190, 220, 250, 280, 310, 360)
RPMS = (9000, 10000, 10500, 11000, 11500, 12000, 12600)
EMPTY_KG, FUEL_PER_KM, SPARE_KG = 800.0, 0.31, 2.0  # race weight without fuel [R], fuel burnt [M] and left at the flag [E]
ROBUST = 0.5                           # m/s^2 beyond which a sample counts less
LAPS, SETTLING = 7, 3                  # of the simulated car: laps driven, of which the first ones do not count


class Samples(NamedTuple):
    """Moments at full throttle on a straight. `car`: number of the lap they come from."""
    v: np.ndarray
    along: np.ndarray   # m/s^2, the pull of the hill taken out
    rpm: np.ndarray
    flap: np.ndarray
    since: np.ndarray
    car: np.ndarray
    mass: np.ndarray


# ------------------------------------------------------------------ the real laps

def driven(car: np.ndarray, length: float, lap_s: float) -> np.ndarray:
    """m since the line at each sample of a whole lap."""
    t, v = car[:, 0], car[:, 1] / 3.6
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    s -= np.interp(0.0, t, s)
    return s * length / np.interp(lap_s, t, s)


def samples(circuit: str, car: np.ndarray, place_t: np.ndarray, place_s: np.ndarray, number: int, mass: float) -> Samples:
    """`car`: t s, speed km/h, throttle %, brake, gear, flap; about 4 a second. The gear box must be at rest."""
    road, raw = load_road(circuit, CARS[CORRECTED]), car[:, 0]
    t = np.arange(raw[0], raw[-1], STEP_S)
    held = np.clip(np.searchsorted(raw, t, side="right") - 1, 0, len(raw) - 2)
    v, s = np.interp(t, raw, car[:, 1] / 3.6), np.interp(t, place_t, place_s)
    at = lambda values: np.interp(s, road.track.s, values, period=road.track.length)
    along = savgol_filter(v, SMOOTH, 1, deriv=1, delta=STEP_S) + GRAVITY * np.sin(at(road.slope))
    full = np.interp(t, raw, car[:, 2]) >= FULL
    since = STEP_S * (np.arange(len(t)) - np.maximum.accumulate(np.where(full, -1, np.arange(len(t)))))
    gear = car[held, 4].astype(int)
    use = (minimum_filter1d(full.astype(int), SMOOTH) > 0) & (v**2 * np.abs(at(road.track.curvature)) < STRAIGHT_G * GRAVITY)
    use &= (v > LEAST_V) & (np.diff(raw)[held] < LONGEST_GAP_S) & (gear == car[held + 1, 4]) & (gear > 0)
    rpm = 60 * v / np.array(MEASURED_GEARS)[np.maximum(gear, 1) - 1]
    return Samples(*(x[use] for x in (v, along, rpm, car[held, 5] >= 10, since, np.full(len(t), number), np.full(len(t), mass))))


def joined(parts: list[Samples]) -> Samples:
    return Samples(*(np.concatenate(columns) for columns in zip(*parts)))


def place_on_lap(track, matrix: np.ndarray, place: np.ndarray) -> np.ndarray:
    points = np.column_stack([place[:, 1:3], np.ones(len(place))]) @ matrix
    near = [np.argmin(((track.centre - p) ** 2).sum(axis=1)) for p in points]
    return np.unwrap(track.s[near], period=track.length)


def real_laps(circuit: str) -> tuple[Samples, Samples | None]:
    """(qualifying, race before and after a stop) of the same cars, None without race data."""
    track, folder = load_road(circuit, CARS[CORRECTED]).track, LOCAL / circuit
    laps, stops, book = np.load(folder / "qualifying.npz"), np.load(folder / "pits.npz"), json.loads((folder / "race.json").read_text())
    numbers = [int(k[:-4]) for k in laps.files if k.endswith("_car")]
    first, best = numbers[0], CARS[CORRECTED].mass
    s = driven(laps[f"{first}_car"], track.length, float(laps[f"{first}_lap_s"]))
    raw = laps[f"{first}_place"]
    points = lay_on_road(track, raw[:, 1:3], np.interp(raw[:, 0], laps[f"{first}_car"][:, 0], s))[0]
    matrix = np.linalg.lstsq(np.column_stack([raw[:, 1:3], np.ones(len(raw))]), points, rcond=None)[0]
    quick, race = [], []
    for n in numbers:
        car = laps[f"{n}_car"]
        s = driven(car, track.length, float(laps[f"{n}_lap_s"]))
        quick.append(samples(circuit, car, car[:, 0], s, n, best))
    whole = max(lap["lap_number"] for lap in book["laps"])
    for n in (n for n in numbers if f"{n}_car" in stops.files):
        lap = next(p["lap_number"] for p in book["pits"] if p["driver_number"] == n and p["lap_number"] >= 3)
        place = stops[f"{n}_place"]
        mass = EMPTY_KG + SPARE_KG + FUEL_PER_KM * track.length / 1000 * (whole - lap)
        race.append(samples(circuit, stops[f"{n}_car"], place[:, 0], place_on_lap(track, matrix, place), n, mass))
    return joined(quick), joined(race) if race else None


# ------------------------------------------------------------------ power and drag

def without_drag(x: Samples) -> np.ndarray:
    """W at the wheels, but for what the air takes."""
    car = CARS[CORRECTED]
    load = x.mass * GRAVITY + 0.5 * AIR_DENSITY * car.lift_area * x.v**2
    return (x.mass * car.rotating * x.along + car.rolling * load) * x.v


def air(x: Samples) -> np.ndarray:
    return 0.5 * AIR_DENSITY * x.v**3


def fit(laps: dict[str, Samples], curve, level: float | None = None) -> tuple[float, dict[tuple[str, int], float], dict[str, float], dict[str, np.ndarray]]:
    """One power for all, times `curve(rpm)`; a drag area for every lap; the area that the flap saves for every circuit.
    Returns them and the misses in m/s^2, real minus fitted. `level`: this power (W) instead of the best one."""
    cars = [(c, n) for c, x in laps.items() for n in np.unique(x.car)]
    x = joined(list(laps.values()))
    where = np.concatenate([np.full(len(p.v), i) for i, p in enumerate(laps.values())])
    per = x.mass * CARS[CORRECTED].rotating * x.v          # W for 1 m/s^2
    names = list(laps)
    table = np.zeros((len(x.v), 1 + len(cars) + len(names)))
    table[:, 0] = 1e3 * curve(x.rpm) / per
    for k, (c, n) in enumerate(cars):
        mine = (where == names.index(c)) & (x.car == n)
        table[mine, 1 + k] = -air(x)[mine] / per[mine]
    for i in range(len(names)):
        table[:, 1 + len(cars) + i] = np.where((where == i) & x.flap, air(x) / per, 0.0)
    wanted, weight = without_drag(x) / per, np.ones(len(x.v))
    given = 0.0 if level is None else table[:, 0] * level / 1e3
    if level is not None:
        table[:, 0] = 0.0
    for _ in range(15):
        found = np.linalg.lstsq(table * weight[:, None], (wanted - given) * weight, rcond=None)[0]
        miss = wanted - given - table @ found
        weight = (1 + (miss / ROBUST) ** 2) ** -0.25
    return (level or 1e3 * found[0], dict(zip(cars, found[1:])), dict(zip(names, found[1 + len(cars):])),
            {c: miss[where == i] for i, c in enumerate(names)})


def power_of(circuit: str, x: Samples, drag: dict, flap: dict) -> np.ndarray:
    """W at the wheels of each sample."""
    area = np.array([drag[circuit, n] for n in x.car]) - flap[circuit] * x.flap
    return without_drag(x) + area * air(x)


CURVES = {"before": lambda rpm: np.minimum(rpm / FULL_POWER_RPM, 1.0),           # the compiled step by itself
          "now": lambda rpm: ENGINE_SHARE * EngineMap().share(rpm) + 1 - ENGINE_SHARE}


def print_pull(groups: dict[str, list[str]]) -> None:
    """Acceleration on the straights of qualifying laps, ours less the real one, by speed and by rpm. The power comes from the
    fit circuits; drag is free for every lap and the flap for every circuit, so only the shape is judged."""
    laps = {g: {c: real_laps(c)[0] for c in names} for g, names in groups.items()}
    for name, curve in CURVES.items():
        level = fit(laps["fit"], curve)[0]
        alone = [fit({c: x for c, x in laps["fit"].items() if c != out}, curve)[0] / 1e3 for out in laps["fit"]]
        print(f"\n{name}: {level / 1e3:.0f} kW on the fit circuits, without one of them {', '.join(f'{a:.0f}' for a in alone)}")
        for g, found in laps.items():
            miss = -np.concatenate(list(fit(found, curve, level)[3].values()))
            x = joined(list(found.values()))
            free = fit(found, curve)[0]
            print(f"  {g:6} rms {np.sqrt(np.mean(np.clip(miss, -3, 3) ** 2)):.3f}, median size {np.median(np.abs(miss)):.3f} m/s2; its own power {free / 1e3:.0f} kW")
            for what, values, edges in (("km/h", 3.6 * x.v, SPEEDS_KMH), ("rpm", x.rpm, RPMS)):
                cells = [(m := miss[(values >= a) & (values < b)], f"{a}-{b}") for a, b in zip(edges[:-1], edges[1:])]
                print(f"    {what:5}" + "  ".join(f"{label} {np.median(m):+.3f} ({len(m)})" for m, label in cells if len(m) > 20))
                sizes = [abs(np.median(m)) for m, _ in cells if len(m) > 20]
                print(f"         mean size over the bins {np.mean(sizes):.3f}")


# ------------------------------------------------------------------ the simulated car

def simulated(circuit: str) -> tuple[np.ndarray, np.ndarray]:
    """(s since the throttle was opened, W at the wheels) on the straights of the car as it races, driven by the rules."""
    from f1sim.sim.dynamics import FORCE
    from f1sim.viewer.grand_prix import RaceSession

    session = RaceSession(circuit, cars=1, laps=LAPS)
    race, sim, since, rows = session.race, session.sim, 0.0, []
    while not race.finished and race.t < 200 * LAPS:
        session.step()
        since = since + sim.dt if sim.last_pedal[0] > 0.98 else 0.0
        bend = abs(sim.tracks[0].curvature[sim.near[0]])
        if race.laps_done[0] >= SETTLING and since > 0.3 and sim.v[0] > LEAST_V and sim.v[0] ** 2 * bend < STRAIGHT_G * GRAVITY:
            rows.append((since, sim.force[0, FORCE["engine_w"]]))
    if race.out[0]:
        raise RuntimeError(f"the rule driver was out at {circuit}, {sim.s[0]:.0f} m")
    return tuple(np.array(rows).T)


# ------------------------------------------------------------------ report

def bins(since: np.ndarray, power: np.ndarray, middle=np.median) -> list[tuple[float, int]]:
    """kW and number of samples for every span of SINCE_S."""
    inside = [(since >= a) & (since < b) for a, b in zip(SINCE_S[:-1], SINCE_S[1:])]
    return [(float(middle(power[i])) / 1e3 if i.any() else np.nan, int(i.sum())) for i in inside]


def row(name: str, found: list[tuple[float, int]], counted: bool = True) -> str:
    return f"  {name:24}" + "".join(f"{'-':>12}" if n == 0 else f"{kw:6.0f}" + (f" ({n:4})" if counted else " " * 6) for kw, n in found)


def report(group: str, names: list[str], real_only: bool) -> None:
    pairs = {c: real_laps(c) for c in names}
    quick = {c: p[0] for c, p in pairs.items()}
    level, drag, flap, miss = fit(quick, CURVES["now"])
    wheels = CARS[CORRECTED].power / 1e3
    print(f"\n{group}: {', '.join(names)}\n  qualifying power {level / 1e3:.0f} kW at the wheels ({len(drag)} laps); the car has {wheels:.0f}")
    print(f"  {'kW, s after throttle':24}" + "".join(f"{f'{a}-{b}':>9}   " for a, b in zip(SINCE_S[:-1], SINCE_S[1:])))
    ours, theirs = [], []
    for c, (q, r) in pairs.items():
        shares = [] if r is None else [(r.since, power_of(c, r, drag, flap) * wheels * 1e3 / level)]
        theirs += shares
        if shares:
            print(row(f"{c} race, real", bins(*shares[0])))
        if not real_only:
            ours.append(simulated(c))
            print(row(f"{c} race, simulated", bins(*ours[-1]), False))
    print(row("all, real", real := bins(*(np.concatenate(x) for x in zip(*theirs)))))
    if ours:
        print(row("all, simulated", sim := bins(*(np.concatenate(x) for x in zip(*ours))), False))
        gaps = [abs(a[0] - b[0]) for a, b in zip(real, sim) if a[1] and b[1]]
        print(f"  mean size of the error {np.mean(gaps):.1f} kW")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuits", nargs="+")
    parser.add_argument("--pull", action="store_true", help="acceleration by speed and rpm instead, before and after engine_map.py")
    parser.add_argument("--real", action="store_true", help="leave the simulated car out")
    args = parser.parse_args()
    groups = {"chosen": args.circuits} if args.circuits else {"fit": list(FITTED_ON), "check": list(CHECK)}
    if args.pull:
        others = [c.name for c in sorted(LOCAL.iterdir()) if c.name not in (*FITTED_ON, *CHECK, "LasVegas", "Miami")]
        print_pull({"fit": list(FITTED_ON), "check": list(CHECK), "other": others})
        return
    for group, names in groups.items():
        report(group, names, args.real)


if __name__ == "__main__":
    main()
