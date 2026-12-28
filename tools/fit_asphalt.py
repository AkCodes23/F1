"""The grip of each circuit's asphalt, from the slowest speeds of a real lap: the table GRIP of car/asphalt.py.

    .venv/Scripts/python.exe tools/fit_asphalt.py [--circuit Miami ...]        about a minute per circuit with a line that is not known yet

The ideal lap is worked out for several grips on the line of the average asphalt. The mean error of all circuits belongs to the car and stays: a circuit only
gets its distance from that mean, and less the fewer corners it has (`SPREAD_BETWEEN`, `SPREAD_WITHIN`: from an analysis of variance over
23 circuits and 189 corners). Lap times are printed but not used: with one grip for all they scatter by 1.7%, with these by 0.9%.
"""
from __future__ import annotations

import argparse

import numpy as np

from f1sim.car.asphalt import GRIP, on_asphalt
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.realism.lap import CACHE, REAL_MARGIN_M, corner_rows, ideal_along, least_margin, real_of, why_no_lap
from f1sim.track.fast_line import cached_fast_line
from f1sim.track.road import circuits, load_road
from f1sim.validate_traces import seen_like

GRIPS = np.linspace(0.84, 1.12, 8)
FINE = np.linspace(0.84, 1.12, 281)
SPREAD_WITHIN = 10.2     # %, of the speed error between corners of one circuit [M]
SPREAD_BETWEEN = 6.0     # %, of the grip between circuits: 3.4% of speed [M]


def scan(circuit: str) -> tuple[np.ndarray, np.ndarray]:
    """Speed errors in % (grips, corners) and lap time errors in % (grips), on the grips of FINE."""
    car = on_asphalt(race_car(CORRECTED, circuit), 1.0 / GRIP.get(circuit, 1.0))
    road, real = load_road(circuit, car), real_of(circuit)[0]
    line = cached_fast_line(road, car, least_margin(circuit, REAL_MARGIN_M), CACHE)
    speeds, laps = [], []
    for grip in GRIPS:
        ideal = ideal_along(circuit, on_asphalt(car, grip), line)
        rows = corner_rows(real, seen_like(ideal, real, road.track.length), road.track.length)
        speeds.append([100 * np.log(r["ours_kmh"] / r["real_kmh"]) for r in rows])
        laps.append(100 * np.log(ideal.lap_s / real.lap_s))
    return np.array([np.interp(FINE, GRIPS, e) for e in np.array(speeds).T]).T, np.interp(FINE, GRIPS, laps)


def best_grip(errors: np.ndarray, usual: float) -> int:
    """Index in FINE of the grip that brings the corners closest to the `usual` error."""
    cost = np.sum(((errors - usual) / SPREAD_WITHIN) ** 2, axis=1) + (100 * np.log(FINE) / SPREAD_BETWEEN) ** 2
    return int(np.argmin(cost))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", nargs="+", help="print only these; the mean error always needs all")
    known = [name for name in circuits(race_car(CORRECTED, "Spielberg")) if not why_no_lap(name)]
    chosen = parser.parse_args().circuit or known
    found, one = {name: scan(name) for name in known}, int(np.abs(FINE - 1.0).argmin())
    usual = float(np.mean([speeds[one].mean() for speeds, _ in found.values()]))
    print(f"mean error of the slowest speed with one grip: {usual:+.1f}%")
    before, after = [], []
    for name, (speeds, laps) in found.items():
        best = best_grip(speeds, usual)
        before.append(laps[one])
        after.append(laps[best])
        if name in chosen:
            print(f'    "{name}": {FINE[best]:.3f},  # {speeds.shape[1]} corners, lap {laps[one]:+.1f}% -> {laps[best]:+.1f}%')
    print(f"lap time errors: mean {np.mean(before):+.2f}% -> {np.mean(after):+.2f}%, spread {np.std(before):.2f}% -> {np.std(after):.2f}%")


if __name__ == "__main__":
    main()
