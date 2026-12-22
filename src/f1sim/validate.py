"""Compare the car's ideal lap with the fastest real 2023-2025 qualifying lap on the same circuit.

    python -m f1sim.validate                # table for all circuits
    python -m f1sim.validate --flat         # the same without hills and banking
    python -m f1sim.validate --car f1-2025-calibrated    # with circuit wings on its fastest line, as in f1sim.realism
The ideal lap is worked out from the car's limits along the racing line (no driver involved), so a
difference here is the car or the track, never the AI. `--line`: as in validate_corners.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from f1sim.car.params import CARS, HillsAlong, speed_profile
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.track.fast_line import cached_fast_line
from f1sim.track.line import Line, racing_line
from f1sim.track.road import circuits, load_road

REFERENCE = Path(__file__).resolve().parents[2] / "data" / "reference"
FITTED_ON = ("Monza", "Budapest", "Spielberg", "Sakhir")  # the rest are the test
DRS_OPEN = 10            # OpenF1: 10, 12 and 14 mean the flap is open
CORNER_WINDOW_M = 60.0   # a real corner is matched with the slowest point this close to it
CORNER_DIP = 0.93        # a corner is where speed falls below this share of the fastest point nearby


@dataclass(frozen=True)
class RealLap:
    time_s: float
    share: np.ndarray   # distance as a share of the lap, 0..1
    speed: np.ndarray   # m/s
    drs: np.ndarray


@lru_cache(maxsize=None)
def real_lap(circuit: str) -> RealLap:
    total = json.loads((REFERENCE / "laps.json").read_text())[circuit]["lap_s"]
    d = np.genfromtxt(REFERENCE / f"{circuit}.csv", delimiter=",", names=True)
    t = np.linspace(0, total, int(total * 20))
    speed = np.interp(t, d["time"], d["speed"] / 3.6)
    distance = np.concatenate([[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    nearest = np.clip(np.searchsorted(d["time"], t), 0, len(d) - 1)
    return RealLap(total, distance / distance[-1], speed, d["drs"][nearest] >= DRS_OPEN)


@lru_cache(maxsize=None)
def cached_line(circuit: str, car) -> Line:
    return racing_line(load_road(circuit, car).track)


def ideal_lap(circuit: str, car, hills: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """(distance share, speed, lap time) with DRS open where the real driver had it open."""
    line, real = cached_line(circuit, car), real_lap(circuit)
    share = line.s / line.length
    flap = real.drs[np.clip(np.searchsorted(real.share, share), 0, len(real.drs) - 1)]
    v, _, seconds = speed_profile(line, car, flap, HillsAlong(load_road(circuit, car), line) if hills else None)
    return share, v, seconds


def corners(share: np.ndarray, speed: np.ndarray, length: float) -> np.ndarray:
    """Indices of the slowest point of each corner."""
    n = len(speed)
    reach = max(2, int(CORNER_WINDOW_M / length * n))
    around = np.stack([np.roll(speed, k) for k in range(-reach, reach + 1)])
    wide = np.stack([np.roll(speed, k) for k in range(-4 * reach, 4 * reach + 1, 2)])
    lowest = np.flatnonzero((speed <= around.min(axis=0)) & (speed < CORNER_DIP * wide.max(axis=0)))
    return lowest[np.insert(np.diff(lowest) > reach, 0, True)] if len(lowest) else lowest


def limits_of(circuit: str, name: str, hills: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """As `ideal_lap`, for the car called `name` with its wings for the circuit and on its fastest line."""
    from f1sim.validate_car import REAL_MARGIN_M, ideal_along
    car = race_car(name, circuit)
    line = cached_fast_line(load_road(circuit, car), car, REAL_MARGIN_M)
    lap = ideal_along(circuit, car, line, hills)
    return line.s / line.length, lap.v, lap.lap_s


def compare(circuit: str, car, hills: bool = True, lap: tuple | None = None) -> dict:
    """`lap`: another ideal lap than that of `car` on the line of least curvature, in the form of `ideal_lap`."""
    real, line = real_lap(circuit), cached_line(circuit, car)
    share, v, seconds = lap or ideal_lap(circuit, car, hills)
    grid = np.linspace(0, 1, int(line.length / 2), endpoint=False)
    ours, theirs = np.interp(grid, share, v), np.interp(grid, real.share, real.speed)
    window = int(CORNER_WINDOW_M / 2)
    at = corners(grid, theirs, line.length)
    pairs = [(theirs[i], ours[np.arange(i - window, i + window) % len(ours)].min()) for i in at]
    return {"circuit": circuit, "ours_s": seconds, "real_s": real.time_s, "ratio": seconds / real.time_s,
            "top_ours": ours.max() * 3.6, "top_real": theirs.max() * 3.6,
            "corner_bias": float(np.mean([b / a - 1 for a, b in pairs])),
            "corner_error": float(np.mean([abs(b / a - 1) for a, b in pairs])), "corners": len(pairs),
            "trace_rms_kmh": float(np.sqrt(np.mean((ours - theirs) ** 2)) * 3.6)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a car's ideal lap with real qualifying laps.")
    parser.add_argument("--car", default="f1-2025", choices=[n for n, c in CARS.items() if c.dynamic])
    parser.add_argument("--tracks", nargs="*", default=list(circuits(CARS["f1-2025"])))
    parser.add_argument("--flat", action="store_true", help="leave out hills and banking")
    parser.add_argument("--line", choices=("fastest", "curvature"), help="default: the one the car was fitted on")
    args = parser.parse_args()
    fast = args.line == "fastest" or args.line is None and args.car == CORRECTED
    print(f"{'circuit':13}{'ideal':>8}{'real':>9}{'ratio':>7}{'top speed':>13}{'corner speed':>19}{'trace':>9}")
    for circuit in args.tracks:
        r = compare(circuit, CARS[args.car], not args.flat, limits_of(circuit, args.car, not args.flat) if fast else None)
        print(f"{circuit:13}{r['ours_s']:8.2f}{r['real_s']:9.2f}{r['ratio']:7.3f}{r['top_ours']:7.0f}/{r['top_real']:.0f}"
              f"{r['corner_bias']:+9.1%} (±{r['corner_error']:.1%}){r['trace_rms_kmh']:6.0f} km/h"
              f"{'  fitted' if circuit in FITTED_ON else ''}")


if __name__ == "__main__":
    main()
