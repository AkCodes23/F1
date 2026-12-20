"""What the pit wall should expect of the 2025 tyres: writes src/f1sim/race/tyre_plans.py from the simulated ones.

    .venv/Scripts/python.exe tools/make_tyre_plans.py          some minutes; run it again after car/compounds.py or the car changed

Per circuit and tyre: pace against the medium, s lost per lap of age, and the lap from which it falls off faster than that.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from f1sim.car.compounds import CIRCUITS, for_circuit
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.tyre_laps import race_lap, stint
from f1sim.sim.wearing import matched_engine

LAPS = 70
WARM, EARLY = 3, 20        # laps between which the steady loss is read
FALLEN_OFF = 0.5           # s beyond the steady loss
TARGET = Path(__file__).resolve().parents[1] / "src/f1sim/race/tyre_plans.py"
HEAD = '''"""What the pit wall expects of the 2025 tyres at each circuit. Written by tools/make_tyre_plans.py: do not edit the table.

It describes the simulated tyres (car/compounds.py), so that the strategy fits the race they are used in. Where those are
wrong, so is this: the C5 lasts far too long in Montreal, and twelve circuits rest on no race (tools/check_tyres.py).
"""
from __future__ import annotations

from dataclasses import replace

from .strategy import PACES, StintModel

# soft, medium, hard: (s a lap slower than a new medium, s a lap lost per lap of age, laps until it falls off)
PLANS = {
'''
TAIL = '''}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
'''


def plan(circuit: str) -> tuple:
    car = race_car(CORRECTED, circuit)
    lap = race_lap(circuit, car)
    seconds = lap.seconds(stint(lap, for_circuit(circuit, matched_engine(car)), LAPS).grip)
    ages = np.arange(LAPS)
    lines = [np.polyfit(ages[WARM:EARLY], seconds[WARM:EARLY, tyre], 1) for tyre in range(3)]
    found = []
    for tyre, (wear, new) in enumerate(lines):
        off = np.flatnonzero(seconds[:, tyre] - (new + wear * ages) > FALLEN_OFF)
        off = off[off > WARM]
        found.append((round(float(new - lines[1][1]), 2) + 0.0, round(max(float(wear), 0.0), 3), int(off[0]) if len(off) else LAPS))
    return tuple(found)


def main() -> None:
    rows = []
    for circuit in CIRCUITS:
        rows.append(f'    "{circuit}": {plan(circuit)},\n')
        print(rows[-1], end="", flush=True)
    TARGET.write_text(HEAD + "".join(rows) + TAIL, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
