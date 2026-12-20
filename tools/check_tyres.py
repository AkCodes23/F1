"""Real 2025 tyres against the simulated ones: pace gaps, stint lengths and seconds lost per lap.

    .venv/Scripts/python.exe tools/check_tyres.py [--circuit Monza ...] [--effort 0.87] [--off]

Real figures are [R] published ones, sources below. Simulated figures come from sim/tyre_laps.py: no traffic, no safety car,
no track that gains grip, and a driver who never spares his tyres more than `effort` says. So:
  * a longest real stint is a lower bound of what the tyre can do, not its cliff, and the winning car drove it gently;
  * wear, ageing and the road were fitted to the losses of real races and to the longest stints, so `ok` there is no independent
    proof. Held out, 15 of 25 tyres fall in range when only that tyre was hidden from the fit, 10 of 25 when its circuit was;
  * the C1 follows the races, where it is nearly as fast as the C2, and so misses the gap of practice in Catalunya;
  * the rule-based drivers alone, 9 laps at this pace (0.87), used 8 to 19% less of their tyres than here, and at the 0.97 of the race
    window 6 to 22% more (Sakhir, Catalunya, Monza), so a race loses more per lap than the table says;
  * gaps are those of practice, where the softest tyres are judged on one lap.
`--off` shows the tyres that the simulator uses without car/compounds.py. A first run works out racing lines: minutes per circuit.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from f1sim.car.compounds import CIRCUITS, compounds_at, for_circuit
from f1sim.car.race_car import race_car
from f1sim.sim.tyre_laps import EFFORT, race_lap, stint
from f1sim.sim.wearing import matched_engine

CAR = "f1-2025-calibrated"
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


# [M] by tools/measure_stints.py from dry races, compounds with 100 clean laps or more. car/compounds.py was fitted to these, all
# but Montreal's C5: it loses ever more with age, and a road that explained it would break the C4 of the same race.
# 2024 tyres were built differently; their names are taken to be those of 2025, and Austin's hard, which was not, is out.
RACES = {
    "Austin": Race(2024, 28, 47, {"C3": (0.047, 0.036, 0.063, 23)}),
    "Budapest": Race(2025, 22, 32, {"C4": (0.053, 0.045, 0.063, 29), "C3": (0.042, 0.029, 0.054, 30)}),
    "Catalunya": Race(2024, 24, 41, {"C3": (0.081, 0.067, 0.095, 18), "C2": (0.067, 0.057, 0.078, 21), "C1": (0.064, 0.050, 0.078, 26)}),
    "Jeddah": Race(2025, 29, 38, {"C4": (0.101, 0.075, 0.131, 18), "C3": (0.047, 0.037, 0.056, 30)}),
    "Monaco": Race(2025, 22, 43, {"C5": (0.031, 0.018, 0.062, 41), "C4": (0.037, 0.019, 0.054, 47)}),
    "Montreal": Race(2025, 24, 49, {"C5": (0.109, 0.088, 0.131, 15), "C4": (0.027, 0.022, 0.032, 40)}),
    "Monza": Race(2025, 27, 43, {"C4": (0.034, 0.028, 0.041, 31), "C3": (0.024, 0.017, 0.031, 36)}),
    "Sakhir": Race(2024, 18, 24, {"C3": (0.133, 0.114, 0.153, 14), "C1": (0.110, 0.102, 0.117, 19)}),
    "Singapore": Race(2025, 29, 34, {"C5": (0.054, 0.020, 0.085, 22), "C4": (0.041, 0.026, 0.053, 30), "C3": (0.072, 0.058, 0.088, 34)}),
    "Spielberg": Race(2025, 30, 49, {"C4": (0.075, 0.063, 0.089, 23), "C3": (0.062, 0.051, 0.074, 27)}),
    "Suzuka": Race(2025, 14, 21, {"C2": (0.052, 0.046, 0.060, 21), "C1": (0.039, 0.030, 0.048, 28)}),
    "YasMarina": Race(2025, 27, 31, {"C4": (0.108, 0.097, 0.121, 18), "C3": (0.053, 0.046, 0.060, 34)}),
}
# [M] lowest and highest loss over the ways to measure it: fuel figure 30% lower or higher, laps without traffic, no fuel figure.
WAYS = {
    "Austin": {"C3": (0.025, 0.070)}, "Budapest": {"C4": (0.039, 0.068), "C3": (0.028, 0.055)},
    "Catalunya": {"C3": (0.068, 0.097), "C2": (0.053, 0.084), "C1": (0.049, 0.080)},
    "Jeddah": {"C4": (0.073, 0.127), "C3": (0.025, 0.070)}, "Monaco": {"C5": (0.020, 0.056), "C4": (0.025, 0.049)},
    "Montreal": {"C5": (0.078, 0.124), "C4": (0.014, 0.042)}, "Monza": {"C4": (0.013, 0.054), "C3": (0.003, 0.046)},
    "Sakhir": {"C3": (0.110, 0.155), "C1": (0.088, 0.132)},
    "Singapore": {"C5": (0.038, 0.090), "C4": (0.025, 0.058), "C3": (0.052, 0.091)},
    "Spielberg": {"C4": (0.062, 0.089), "C3": (0.050, 0.075)}, "Suzuka": {"C2": (0.029, 0.073), "C1": (0.017, 0.062)},
    "YasMarina": {"C4": (0.093, 0.125), "C3": (0.034, 0.074)},
}
# [M] s per lap that the harder tyre is slower in the race at age FIRST_AGE, with its 95% range: what the C1's grip rests on.
C1_PACE = {"Suzuka": ("C2", 0.10, -0.03, 0.23), "Catalunya": ("C2", 0.05, -0.24, 0.33), "Sakhir": ("C3", 0.08, -0.08, 0.26)}
FIRST_AGE = 3          # as in tools/measure_stints.py

LAPS = 70              # longer than any dry stint of the season
PUSH_EFFORT = 0.94     # of a fast lap in practice, where Pirelli judges the gaps [E]
PUSH_LAPS = 4          # the best of these is the pace of a new tyre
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
    params = base if off else for_circuit(circuit, base)
    return judge(circuit, race_lap(circuit, car, effort), race_lap(circuit, car, PUSH_EFFORT), params)


def judge(circuit: str, lap, fast_lap, params) -> list[Row]:
    run, pace = stint(lap, params, LAPS), fast_lap.seconds(stint(fast_lap, params, PUSH_LAPS).grip).min(axis=0)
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


def race_seconds(circuit: str, effort: float = EFFORT, off: bool = False) -> np.ndarray:
    """Lap times (laps, 3) of the circuit's tyres in the weather of the real race, up to the oldest age measured."""
    race, car = RACES[circuit], race_car(CAR, circuit)
    base = replace(matched_engine(car), air_temp=race.air, road_temp=race.road)
    lap, laps = race_lap(circuit, car, effort), int(max(last for *_, last in race.loss.values())) + 1
    return lap.seconds(stint(lap, base if off else for_circuit(circuit, base), laps).grip)


def race_losses(circuit: str, seconds: np.ndarray) -> dict[str, float]:
    """s per lap of every measured compound, over the ages of the real race."""
    names, out = compounds_at(circuit), {}
    for compound, (*_, last) in RACES[circuit].loss.items():
        ages = np.arange(FIRST_AGE, int(last) + 1)
        out[compound] = float(np.polyfit(ages, seconds[ages, names.index(compound)], 1)[0])
    return out


def print_races(circuits: list[str], effort: float, off: bool) -> None:
    print("\nLoss per lap of tyre age in real races (fuel taken out, 95% range), and simulated in the same weather")
    print(f"{'circuit':12} {'year':4} {'tyre':4} {'real s/lap':>22} {'simulated':>10}       over all ways to measure")
    errors, strict, wide = [], 0, 0
    seconds = {c: race_seconds(c, effort, off) for c in circuits if c in RACES}
    for circuit, table in seconds.items():
        for compound, sim in race_losses(circuit, table).items():
            real, low, high, _ = RACES[circuit].loss[compound]
            least, most = WAYS[circuit][compound]
            errors.append(sim - real)
            strict, wide = strict + (low <= sim <= high), wide + (least <= sim <= most)
            print(f"{circuit:12} {RACES[circuit].year} {compound:4} {real:8.3f} ({low:.3f}..{high:.3f}) {sim:9.3f}  "
                  f"{within(sim, low, high):4} {least:.3f}..{most:.3f} {within(sim, least, most)}")
    if errors:
        print(f"{strict} of {len(errors)} in the 95% range, {wide} in the range over all ways")
        print(f"typical miss {np.median(np.abs(errors)):.3f}, root mean square {np.sqrt(np.mean(np.square(errors))):.3f}, "
              f"mean {np.mean(errors):+.3f} s/lap")
    for circuit, (softer, real, low, high) in C1_PACE.items():
        if circuit in seconds:
            names, new = compounds_at(circuit), seconds[circuit][FIRST_AGE]
            sim = new[names.index("C1")] - new[names.index(softer)]
            print(f"C1 slower than {softer} in {circuit}: real {real:.2f} ({low:.2f}..{high:.2f}), simulated {sim:.2f} {within(sim, low, high)}")


def within(value: float, low: float, high: float, slack: float = 0.0) -> str:
    return "ok" if low - slack <= value <= high + slack else "MISS"


def print_gaps(rows: dict[str, list[Row]]) -> None:
    print("\nPace gap of new tyres, s per lap (+ = the softer is faster; within 0.1 counts as ok)")
    print(f"{'circuit':12} {'step':7} {'real':>12} {'simulated':>10}")
    for circuit, found in rows.items():
        pace = {row.compound: row.pace for row in found}
        for gap in GAPS.get(circuit, ()):
            sim = pace[gap.harder] - pace[gap.softer]
            print(f"{circuit:12} {gap.harder}-{gap.softer[1:]:4} {_span(gap.low, gap.high):>12} {sim:10.2f}  "
                  f"{within(sim, gap.low, gap.high, 0.1):4} {'fitted' if gap.fitted else 'check '}  {gap.source}")


def print_stints(rows: dict[str, list[Row]]) -> None:
    print("\nStints. life: laps until one is 2.5 s slower than lap 5. A real longest stint is a lower bound.")
    print(f"{'circuit':12} {'tyre':4} {'real laps':>10} {'life':>5}      {'real s/lap':>12} {'sim s/lap':>9}"
          f" {'front C':>8} {'rear C':>7}  s lost at the end to wear, heat")
    for circuit, found in rows.items():
        for row in found:
            real, verdict = "", ""
            if row.compound in CLIFFS.get(circuit, {}):
                low, high = CLIFFS[circuit][row.compound]
                real, verdict = f"cliff {low}-{high}", within(row.life, low, high, 2)
            elif row.compound in STINTS.get(circuit, {}):
                least = STINTS[circuit][row.compound]
                real, verdict = f">= {least}", within(row.life, least, np.inf)
            loss = LOSSES.get(circuit, {}).get(row.compound)
            life = f"{row.life}" if row.life < LAPS else f"{LAPS}+"
            print(f"{circuit:12} {row.compound:4} {real:>10} {life:>5} {verdict:4} {_span(*loss) if loss else '':>12}"
                  f" {row.loss:9.3f} {row.front:8.0f} {row.rear:7.0f}  {row.worn:5.2f} {row.aged:5.2f}")


def _span(low: float, high: float) -> str:
    return f"{low:g}" if low == high else f"{low:g}..{high:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", nargs="+", choices=list(CIRCUITS), default=list(CIRCUITS))
    parser.add_argument("--effort", type=float, default=EFFORT, help="share of the grip that the driver uses")
    parser.add_argument("--off", action="store_true", help="the tyres without car/compounds.py")
    args = parser.parse_args()
    rows = {circuit: rows_of(circuit, args.effort, args.off) for circuit in args.circuit}
    print_gaps(rows)
    print_stints(rows)
    print_races(args.circuit, args.effort, args.off)


if __name__ == "__main__":
    main()
