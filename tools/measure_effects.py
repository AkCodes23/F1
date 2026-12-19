"""What each optional effect costs: car-steps per second of a BatchSim with and without it.

    NUMBA_NUM_THREADS=4 python tools/measure_effects.py --cars 1 48 64 1024

Every case gets the same cars at the same places and the same driving. Other programs disturb the clock, so the cases
take turns within every round and each is compared with the case without effects of the same round. Shown are the median
over the rounds and, as the spread, the middle half of them. Nothing is compiled while the clock runs.

Only `step` is timed, or `step` and `observe` with --observe, as training does. Placing cars again is timed by itself.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import numba
import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.sim.cooling import Cooling
from f1sim.sim.damage import Damage
from f1sim.sim.full import all_effects
from f1sim.sim.garage import Garage
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.pressure import Pressures
from f1sim.sim.ride import Ride
from f1sim.sim.weather import Sky, Weather
from f1sim.sim.wheels import Wheels

CAR = "f1-2025"
TRACKS = ["Spielberg", "Monza", "Silverstone", "Suzuka"]
RAIN = Weather(rain=4.0, water=0.5, wind=4.0, gusts=2.0)
NONE, ALL = "none", "all"
CASES = {NONE: lambda: [], "garage": lambda: [Garage()], "sky": lambda: [Sky()], "power unit": lambda: [PowerUnit()],
         "cooling": lambda: [Cooling()], "pressures": lambda: [Pressures()], "wheels": lambda: [Wheels()],
         "damage": lambda: [Damage()], "ride": lambda: [Ride()], ALL: all_effects, "all, rain": lambda: all_effects(RAIN)}
BLOCK_S = 0.04               # s that one timed block should take at least
MIN_STEPS, MAX_STEPS = 20, 200
PLACED = 20                  # cars placed per timed round


@dataclass
class Case:
    sim: BatchSim
    step: list = field(default_factory=list)    # s per car-step, one per round
    place: list = field(default_factory=list)   # s per placed car


def spread_out(sim: BatchSim, seed: int) -> None:
    """Puts every car somewhere on its circuit, at a speed it can hold."""
    rng = np.random.default_rng(seed)
    for c in range(sim.n_cars):
        s = rng.uniform(0, sim.tracks[sim.track_id[c]].length)
        sim.place(c, s, speed=0.8 * sim.safe_speed(c, s))


def drive(sim: BatchSim, pedal: np.ndarray) -> np.ndarray:
    """A cheap driver for many cars: back to the centreline, with the pedals it is given."""
    drift = sim.heading - sim._theta[sim.track_id, sim.near]
    drift = (drift + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack([np.clip(-2.0 * drift - 0.1 * sim.lateral, -1, 1), pedal])


def time_steps(sim: BatchSim, steps: int, seed: int, observe: bool) -> float:
    """Seconds per car-step of one block. Every block starts from fresh places, so that no car is off for long."""
    spread_out(sim, seed)
    pedals = np.random.default_rng(seed).uniform(-0.6, 1.0, (steps, sim.n_cars))
    total = 0.0
    for pedal in pedals:
        actions = drive(sim, pedal)
        start = time.perf_counter()
        sim.step(actions)
        if observe:
            sim.observe()
        total += time.perf_counter() - start
    return total / (steps * sim.n_cars)


def time_places(sim: BatchSim) -> float:
    start = time.perf_counter()
    for k in range(PLACED):
        sim.place(k % sim.n_cars, 50.0 * k, speed=50.0)
    return (time.perf_counter() - start) / PLACED


def measure(n_cars: int, names: list[str], rounds: int, observe: bool = False) -> dict[str, Case]:
    """Times the cases, taking turns. NONE is always one of them."""
    cases = {}
    for name in dict.fromkeys([NONE, *names]):
        sim = BatchSim(TRACKS, n_cars, CAR, wearing=True, effects=CASES[name]())
        sim.free_drive = True  # a car that leaves the road must not make the step cheaper
        cases[name] = Case(sim)
    for case in cases.values():  # compiles everything
        per_step = min(time_steps(case.sim, 5, seed, observe) for seed in range(3)) * n_cars
        time_places(case.sim)
    steps = int(np.clip(BLOCK_S / per_step, MIN_STEPS, MAX_STEPS))
    order = list(cases.values())
    for k in range(rounds):
        for case in order[k % len(order):] + order[: k % len(order)]:
            case.step.append(time_steps(case.sim, steps, k, observe))
            case.place.append(time_places(case.sim))
    return cases


def slowdown(case: Case, base: Case) -> np.ndarray:
    """Time against the case without effects: lower quartile, median and upper quartile over the rounds."""
    return np.percentile(np.divide(case.step, base.step), [25, 50, 75])


def report(n_cars: int, cases: dict[str, Case]) -> None:
    print(f"\n{n_cars} cars, {numba.get_num_threads()} threads\n"
          f"{'effects':12} {'car-steps/s':>12} {'time':>7} {'middle half':>14} {'us/step':>9} {'us/place':>9}")
    for name, case in cases.items():
        low, middle, high = slowdown(case, cases[NONE])
        each = np.median(case.step)
        print(f"{name:12} {1 / each:12,.0f} {middle:6.2f}x {low:6.2f} - {high:.2f} {1e6 * each * n_cars:9.0f} "
              f"{1e6 * np.median(case.place):9.0f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cars", type=int, nargs="+", default=[1, 64, 1024], help="batch sizes; training uses 64 and 1024")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--observe", action="store_true", help="time what training does: step and observe")
    args = parser.parse_args()
    for n_cars in args.cars:
        report(n_cars, measure(n_cars, args.cases, args.rounds, args.observe))


if __name__ == "__main__":
    main()
