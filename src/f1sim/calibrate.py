"""The car against real laps twice: its ideal lap and the lap our own driver drives, both on the fastest line of that car.

    python -m f1sim.calibrate                          "f1-2025-calibrated", real against ideal and driven laps
    python -m f1sim.calibrate --car f1-2025 Monza Spa
    python -m f1sim.calibrate --tyres                  which tyre grip the fit circuits ask for (some minutes)
    python -m f1sim.calibrate --brakes                 which braking force the stops of up to 14 cars on the fit circuits ask for

A real driver in qualifying is about where ours is, 1% slower than the ideal lap, so the tyres are fitted to that.
Results per group of circuits as in validate_car. Docs: docs/CALIBRATION.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from f1sim.car.dynamic import COMBINED_CAP, DynamicCar
from f1sim.car.params import CARS
from f1sim.car.race_car import race_car
from f1sim.car.wings import at_circuit
from f1sim.sim.expert import ExpertDriver
from f1sim.track.fast_line import cached_fast_line
from f1sim.track.road import circuits, least_margin, load_road
from f1sim.validate import FITTED_ON
from f1sim.validate_car import ideal_along, ideal_on, measure, real_of, summarise
from f1sim.validate_traces import Trace, drive, flying_lap

CAR = "f1-2025-calibrated"
# A real qualifying lap against the ideal lap of the same car, in corner speed and time [E]: our driver, who practises every corner,
# is 0.5 to 1.7% slower than it on seven circuits, mean 1.2% (docs/CALIBRATION.md). A driver between the two moves the grip by under 1%
DRIVER_LOSS = 0.01
TYRES = (0.70, 0.74, 0.78)         # shares of the tyre grip of "f1-2025" that are tried
BRAKES = (0.62, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86)  # values of `brake_grip` that are tried
OUTLIER = 0.05                     # corners that are farther off than this (as a share) count less
STRAIGHT_KMH = 240.0               # a top of the speed trace counts as the end of a straight from here
TOP_WINDOW_M, TOP_REACH_M, BRAKE_REACH_M, STEP_M = 200.0, 80.0, 120.0, 2.0
WORKERS = 2


def straights(real: Trace, ours: Trace, length: float) -> dict[str, list[tuple[float, float]]]:
    """Speed (km/h) at the end of every straight, and how much later (m) than the real car ours starts to brake."""
    grid = np.arange(0, length, STEP_M)
    v, w = (3.6 * np.interp(grid, lap.s, lap.v, period=length) for lap in (real, ours))
    near = lambda x, i, reach: x[np.arange(i - int(reach / STEP_M), i + int(reach / STEP_M) + 1) % len(grid)].max()
    tops, pairs = [i for i in range(len(grid)) if v[i] >= STRAIGHT_KMH and v[i] == near(v, i, TOP_WINDOW_M)], []
    for i in tops:
        if not pairs or grid[i] - pairs[-1][0] > TOP_WINDOW_M:
            pairs.append((grid[i], v[i], near(w, i, TOP_REACH_M)))
    starts = [lap.s[lap.brake & ~np.roll(lap.brake, 1) & (lap.v > 60.0)] for lap in (real, ours)]
    gaps = [float(starts[1][np.abs(starts[1] - p).argmin()] - p) for p in starts[0]] if len(starts[1]) else []
    return {"end of straight km/h": [p[1:] for p in pairs],
            "brakes later by m": [(0.0, g) for g in gaps if abs(g) < BRAKE_REACH_M]}


def both_laps(circuit: str, car: DynamicCar) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """What validate_car measures, for the ideal lap and for the lap our driver drives."""
    length = load_road(circuit, car).track.length
    laps = {"ideal": ideal_on(circuit, car, 0.0),
            "driven": flying_lap(drive(circuit, car, lambda sim: ExpertDriver(sim, fast=True).act), length)}
    return {kind: measure(circuit, car, lap=lap, more=straights) for kind, lap in laps.items()}


def with_tyres(share: float, start: DynamicCar = CARS[CAR]) -> DynamicCar:
    """The car with this share of the tyre grip of "f1-2025", but braking and driving as hard as `start` on average."""
    if not 0.5 < share <= 1.2:
        raise ValueError(f"the share of tyre grip must be above 0.5 and at most 1.2, got {share}")
    usual, v = DynamicCar(), np.arange(30.0, 80.0)
    car = replace(start, mu_front=usual.mu_front * share, mu_rear=usual.mu_rear * share)

    def same(name: str, what: str, highest: float) -> float:
        force = lambda c: replace(c, brake_force=1e9)._at(what, v)  # the tyres' limit, not that of the discs
        miss = lambda x: np.mean(force(replace(car, **{name: x})) / force(start)) - 1
        return highest if miss(highest) <= 0 else brentq(miss, 0.3, highest)

    return replace(car, brake_grip=same("brake_grip", "stop", COMBINED_CAP), traction=same("traction", "launch", 1.0))


def misses(found: dict[str, list[tuple[float, float]]]) -> np.ndarray:
    """log(ours / real) of the slowest speed and of the time in every corner of an ideal lap, for a driver who loses DRIVER_LOSS to it.
    A speed that is too high and a time that is too short both count as too much grip, so all curves rise the same way."""
    out = []
    for what, sign in (("slowest km/h", 1), ("seconds", -1)):
        pairs = np.array([p for band in ("slow", "medium", "fast") for p in found[f"{what}, {band} corners"]]).reshape(-1, 2)
        out.append(sign * np.log(pairs[:, 1] / pairs[:, 0]) - DRIVER_LOSS)
    return np.concatenate(out)


def ideal_misses(circuit: str, share: float) -> np.ndarray:
    """`misses` of the car with this share of tyre grip and the wings of the circuit, on its own fastest line."""
    return misses(measure(circuit, at_circuit(with_tyres(share), circuit), 0.0))


def best_share(tried: np.ndarray, missed: np.ndarray) -> float:
    """The share of tyre grip with the least misses. `missed`: one row per corner, one column per share tried."""
    if missed.ndim != 2 or missed.shape[1] != len(tried) or len(tried) < 3 or not np.isfinite(missed).all():
        raise ValueError("needs one finite miss per corner and share, and at least three shares")
    curves = np.polyfit(np.log(tried), missed.T, 2)
    cost = lambda x: np.sum(np.sqrt(1 + (np.array([x * x, x, 1.0]) @ curves / OUTLIER) ** 2))
    return float(np.exp(minimize_scalar(cost, bounds=np.log([min(tried), max(tried)]), method="bounded").x))


def print_tyres(names) -> None:
    jobs = [(c, share) for c in names for share in TYRES]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(ideal_misses, *zip(*jobs)))
    per = {c: np.stack(rows[i * len(TYRES):(i + 1) * len(TYRES)], axis=1) for i, c in enumerate(names)}
    tried = np.array(TYRES)
    print(f"share of the tyre grip of f1-2025: {best_share(tried, np.concatenate(list(per.values()))):.3f}")
    for c in names if len(names) > 1 else ():
        print(f"  without {c:12}{best_share(tried, np.concatenate([m for n, m in per.items() if n != c])):.3f}")


def stop_misses(circuit: str, brake_grip: float) -> np.ndarray:
    """log(real / ours) of the time of every stop (realism/stops.py): positive where ours brakes harder. Always on the line of the car
    as it is, so that only the braking differs."""
    from f1sim.realism.stops import stops     # it needs this module

    usual = race_car(CAR, circuit)
    line = cached_fast_line(load_road(circuit, usual), usual, least_margin(circuit, 0.0))
    found = stops(circuit, ideal_along(circuit, replace(usual, brake_grip=brake_grip), line))
    return np.log([r / o for timed in found.values() for r, o in timed])


def best_brakes(missed: dict[float, np.ndarray]) -> float:
    """The `brake_grip` with the least misses. Which stops can be matched changes with it, so the mean cost counts, not the sum."""
    tried = np.array(sorted(missed))
    cost = [np.mean(np.sqrt(1 + (missed[x] / OUTLIER) ** 2)) for x in tried]
    curve = np.polyfit(tried, cost, 2)
    if curve[0] <= 0:
        raise ValueError("the misses have no least value over the shares tried")
    return float(np.clip(-curve[1] / (2 * curve[0]), tried[0], tried[-1]))


def print_brakes(names) -> None:
    jobs = [(c, share) for c in names for share in BRAKES]
    with ProcessPoolExecutor(WORKERS) as pool:
        found = dict(zip(jobs, pool.map(stop_misses, *zip(*jobs))))
    if not any(len(m) for m in found.values()):
        raise SystemExit("no laps here (data/local/openf1); fetch them with tools/fetch_more_laps.py")
    best = lambda circuits: best_brakes({x: np.concatenate([found[c, x] for c in circuits]) for x in BRAKES})
    print(f"brake_grip: {best(names):.3f}, the car has {CARS[CAR].brake_grip}")
    for c in names if len(names) > 1 else ():
        print(f"  without {c:12}{best([n for n in names if n != c]):.3f}")


def print_comparison(car: DynamicCar, names) -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        found = dict(zip(names, pool.map(both_laps, names, [car] * len(names))))
    for kind in ("ideal", "driven"):
        print(f"== {kind} lap against the real one: mean error, (mean size of the error), events")
        for metric, groups in summarise({c: f[kind] for c, f in found.items()}).items():
            print(f"{metric:32}" + " | ".join(f"{g} {r['bias']:+.2f} ({r['size']:.2f}) {r['pairs']}" for g, r in groups.items()))
    for c, f in found.items():
        print(f"{c:13}real {real_of(c)[0].lap_s:7.2f}" + "".join(f"  {k} {f[k]['lap s'][0][1]:7.2f}" for k in f))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = list(circuits(CARS[CAR]))
    parser.add_argument("circuits", nargs="*", metavar="circuit", help="default: all 16, with --tyres or --brakes the fit circuits")
    parser.add_argument("--car", default=CAR, choices=[n for n, c in CARS.items() if c.dynamic])
    parser.add_argument("--tyres", action="store_true")
    parser.add_argument("--brakes", action="store_true")
    args = parser.parse_args()
    if unknown := set(args.circuits) - set(known):
        parser.error(f"unknown circuit {', '.join(sorted(unknown))}; choose from {', '.join(known)}")
    if args.tyres:
        print_tyres(args.circuits or FITTED_ON)
    elif args.brakes:
        print_brakes(args.circuits or FITTED_ON)
    else:
        print_comparison(CARS[args.car], args.circuits or known)


if __name__ == "__main__":
    main()
