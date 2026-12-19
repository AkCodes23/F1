"""What each set-up does to an ideal lap: python -m f1sim.validate_setup [circuit ...]

Expected: little wing wins at Monza, much wing at Monaco. The ideal lap has no gears, so `final_drive` does not show here.
"""
from __future__ import annotations

import argparse

import numpy as np

from f1sim.car.params import CARS, HillsAlong, speed_profile
from f1sim.car.setup import Setup, tuned
from f1sim.track.road import load_road
from f1sim.validate import cached_line

LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def lap(circuit: str, setup: Setup, name: str = "f1-2025") -> tuple[float, float]:
    """(seconds, top speed in m/s) of the ideal lap with DRS, on the standard car's racing line."""
    car = CARS[name]
    road, line = load_road(circuit, car), cached_line(circuit, car)
    flap = road.drs[np.searchsorted(road.track.s, line.station_s, side="right") - 1]
    speed, _, seconds = speed_profile(line, tuned(car, setup), flap, HillsAlong(road, line))
    return seconds, float(speed.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("circuits", nargs="*", default=["Monza", "Spielberg", "Monaco"])
    for circuit in parser.parse_args().circuits:
        for level in LEVELS:
            seconds, top = lap(circuit, Setup(front_wing=level, rear_wing=level))
            print(f"{circuit:12} wings {level:+.1f}  {seconds:7.2f} s  top {3.6 * top:5.0f} km/h", flush=True)
        for bias in (0.50, 0.57, 0.65):
            print(f"{circuit:12} bias  {bias:.2f}  {lap(circuit, Setup(brake_bias=bias))[0]:7.2f} s", flush=True)


if __name__ == "__main__":
    main()
