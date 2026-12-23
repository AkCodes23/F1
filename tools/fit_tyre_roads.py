"""How fast each circuit really uses up its tyres: the factors `road` of car/compounds.py, from the losses of real races.

    .venv/Scripts/python.exe tools/fit_tyre_roads.py [--circuit Miami ...]          a few minutes

One number per circuit, whatever tyres it saw: how compounds differ is one law for all circuits (SLICKS). A race measures a loss only to
within its 95% range, so inside the range every value is as good; outside, the miss counts as it is, not squared, so that one odd
tyre (Singapore's C3) does not pull the others off. Montreal's C5 stays out: it lost ever more in stints of 15 laps, and a road that
explained it would break the C4 that ran 56 laps in the same race. Equal misses are parted by the distance to the measured values.
`circuits left out`: how well the typical factor of all the others does on a circuit; that is what to expect where no race was measured.
"""
from __future__ import annotations

import argparse

import numpy as np

from f1sim.car.compounds import CIRCUITS
from f1sim.realism.tyres import RACES, race_losses, race_seconds

FACTORS = np.geomspace(0.1, 5.0, 14)    # at which the simulated losses are worked out
FINE = np.linspace(np.log(0.1), np.log(5.0), 800)
LEFT_OUT = (("Montreal", "C5"),)
TIE = 0.02                              # weight of the distance to the measured value itself


def curves(circuit: str, factors=FACTORS) -> dict[str, np.ndarray]:
    """Loss of every measured compound at each of `factors`."""
    found = [race_losses(circuit, race_seconds(circuit, road=float(f))) for f in factors]
    return {compound: np.array([row[compound] for row in found]) for compound in RACES[circuit].loss}


def miss(circuit: str, table: dict, factor_log, factors=FACTORS) -> np.ndarray:
    """s per lap outside the measured ranges, summed over the compounds."""
    total = 0.0
    for compound, (real, low, high, _) in RACES[circuit].loss.items():
        if (circuit, compound) in LEFT_OUT:
            continue
        ours = np.interp(factor_log, np.log(factors), table[compound])
        total = total + np.maximum(low - ours, 0) + np.maximum(ours - high, 0) + TIE * np.abs(ours - real)
    return total


def best_factor(circuit: str, table: dict) -> float:
    """Logarithm of the factor that fits best: looked for over all of `table`, then closely around what that gave."""
    rough = FINE[np.argmin(miss(circuit, table, FINE))]
    near = np.linspace(rough - 0.12, rough + 0.12, 9)
    fine = np.linspace(near[0], near[-1], 400)
    return float(fine[np.argmin(miss(circuit, curves(circuit, np.exp(near)), fine, np.exp(near)))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", nargs="+", choices=list(RACES), default=list(RACES))
    names = parser.parse_args().circuit
    tables, best = {}, {}
    for name in names:
        tables[name] = curves(name)
        best[name] = best_factor(name, tables[name])
        print(f"{name:12} road {np.exp(best[name]):.2f}, now {CIRCUITS[name].road:.2f}; measured = {np.exp(best[name]) / CIRCUITS[name].abrasion:.3f}", flush=True)
    if len(names) < 3:
        return
    errors, inside = [], 0
    for name in names:
        typical = np.median([best[other] for other in names if other != name])
        for compound, (real, low, high, _) in RACES[name].loss.items():
            ours = float(np.interp(typical, np.log(FACTORS), tables[name][compound]))
            errors, inside = errors + [ours - real], inside + (low <= ours <= high)
    print(f"circuits left out: {inside} of {len(errors)} in the 95% range, root mean square {np.sqrt(np.mean(np.square(errors))):.3f} s/lap")


if __name__ == "__main__":
    main()
