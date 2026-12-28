"""What the pit wall should expect of the 2025 tyres: writes src/f1sim/race/tyre_plans.py from the simulated ones.

    .venv/Scripts/python.exe tools/make_tyre_plans.py [--circuit Miami ...]          some minutes for all; run it again after car/compounds.py or the car changed

In the usual weather of the circuit's race. Per circuit and tyre: pace against the medium, s lost per lap of age, and the lap from which it falls off faster than that.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from f1sim.car.compounds import CIRCUITS, for_circuit
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.race.tyre_plans import PLANS
from f1sim.sim.climate import circuit_weather
from f1sim.sim.tyre_laps import race_lap, stint
from f1sim.sim.wearing import matched_engine

LAPS = 70
WARM_SEARCH, FIT_LAPS = 15, 15  # start after each tyre's peak grip so warm-up never flattens the slope
FALLEN_OFF = 0.5                 # s beyond the steady loss
TARGET = Path(__file__).resolve().parents[1] / "src/f1sim/race/tyre_plans.py"
HEAD = '''"""What the pit wall expects of the 2025 tyres at each circuit. Written by tools/make_tyre_plans.py: do not edit the table.

It describes the simulated tyres (car/compounds.py), so that the strategy fits the race they are used in. Where those are
wrong, so is this: the C5 lasts far too long in Montreal, and Melbourne, Silverstone and Spa rest on no race (tools/check_tyres.py).
A life of 70 laps means that the tyre never falls off faster than it always lost. Real ones do not either: of 42 tyres in 21 dry
races, 15 lost less per lap with age, 5 more, and 22 the same (docs/CALIBRATION.md, "Tyre life").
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
    car, day = race_car(CORRECTED, circuit), circuit_weather(circuit)
    lap, base = race_lap(circuit, car), replace(matched_engine(car), air_temp=day.air_temp, road_temp=day.road_temp)
    seconds = lap.seconds(stint(lap, for_circuit(circuit, base), LAPS).grip)
    ages = np.arange(LAPS)
    warms = [int(np.argmin(seconds[:WARM_SEARCH, tyre])) for tyre in range(3)]
    lines = [np.polyfit(ages[w:w + FIT_LAPS], seconds[w:w + FIT_LAPS, tyre], 1) for tyre, w in enumerate(warms)]
    found = []
    for tyre, (w, (wear, new)) in enumerate(zip(warms, lines)):
        off = np.flatnonzero(seconds[:, tyre] - (new + wear * ages) > FALLEN_OFF)
        off = off[off > w]
        found.append((round(float(new - lines[1][1]), 2) + 0.0, round(max(float(wear), 0.0), 3), int(off[0]) if len(off) else LAPS))
    # A softer tyre loses more per lap from the start and may so never fall off its own line by that much: it does not last longer for it.
    lives = np.minimum.accumulate([life for *_, life in found][::-1])[::-1]
    return tuple((new, wear, int(life)) for (new, wear, _), life in zip(found, lives))


def main() -> None:
    from f1sim.track.road import circuits

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--circuit", nargs="+", choices=list(CIRCUITS), default=list(CIRCUITS), help="the rows to work out again; the others stay")
    wanted = parser.parse_args().circuit
    rows = []
    known = circuits(race_car(CORRECTED, "Spielberg"))
    for circuit in CIRCUITS:
        found = plan(circuit) if circuit in known and circuit in wanted else PLANS[circuit]  # Las Vegas has no road now: its row stays as it was
        rows.append(f'    "{circuit}": {found},\n')
        print(rows[-1], end="", flush=True)
    TARGET.write_text(HEAD + "".join(rows) + TAIL, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
