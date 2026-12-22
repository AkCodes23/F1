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

import numpy as np

from f1sim.car.compounds import CIRCUITS
from f1sim.car.race_car import race_car
from f1sim.realism.tyres import (CAR, CLIFFS, FIRST_AGE, GAPS, LAPS, LOSSES, RACE_PACE, RACES, STINTS, WAYS, Row, brought, race_losses, race_seconds, rows_of,
                                 within)
from f1sim.sim.tyre_laps import EFFORT
from f1sim.track.road import circuits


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
    print("\nPace of a tyre of age 3 against the next softer one in the race, s per lap (+ = the softer is faster)")
    inside = []
    for circuit, table in seconds.items():
        for harder, softer, real, low, high in RACE_PACE.get(circuit, ()):
            names, new = brought(circuit), table[FIRST_AGE]
            sim = new[names.index(harder)] - new[names.index(softer)]
            inside.append(low <= sim <= high)
            print(f"{circuit:12} {harder}-{softer[1:]} {real:6.2f} ({low:.2f}..{high:.2f}) {sim:6.2f} {within(sim, low, high)}")
    print(f"{sum(inside)} of {len(inside)} in the 95% range")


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
    names = [name for name in CIRCUITS if name in circuits(race_car(CAR, "Spielberg"))]  # Las Vegas has tyres but no road
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", nargs="+", choices=names, default=names)
    parser.add_argument("--effort", type=float, default=EFFORT, help="share of the grip that the driver uses")
    parser.add_argument("--off", action="store_true", help="the tyres without car/compounds.py")
    args = parser.parse_args()
    rows = {circuit: rows_of(circuit, args.effort, args.off) for circuit in args.circuit}
    print_gaps(rows)
    print_stints(rows)
    print_races(args.circuit, args.effort, args.off)


if __name__ == "__main__":
    main()
