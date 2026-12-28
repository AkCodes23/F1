"""The car that goes into a race at a circuit: race_car("f1-2025-calibrated", "Monza").

Only the corrected car and that of 2026 change between circuits. Every other car is returned as it is: drivers were trained on it.
"""
from __future__ import annotations

from dataclasses import replace

from .asphalt import GRIP, on_asphalt
from .dynamic import AIR_DENSITY, DynamicCar
from .params import CARS, CarParams
from .setup import tuned
from .wings import at_circuit, circuit_setup

CORRECTED, NEXT = "f1-2025-calibrated", "f1-2026"
# Metres per turn of the engine. Medians over 16 real laps [M]: 168 samples in 2nd, over 300 in every higher gear.
# 1st comes from 10 samples in Monaco's hairpin, where the clutch may slip: the weakest of them.
MEASURED_GEARS = (0.133, 0.182, 0.223, 0.266, 0.316, 0.365, 0.416, 0.471)


def race_car(name: str, circuit: str, density: float = AIR_DENSITY) -> CarParams | DynamicCar:
    """`density`: kg/m^3 that the simulation will use at this circuit, see wings.wing_level."""
    if name == NEXT:  # the same share of its wings as in 2025: what teams chose in 2026 is not measured [E]
        old = replace(CARS[CORRECTED], gear_m_per_rev=MEASURED_GEARS)
        return tuned(replace(CARS[name], gear_m_per_rev=MEASURED_GEARS), circuit_setup(old, circuit, density))
    if name != CORRECTED:
        return CARS[name]
    winged = at_circuit(replace(CARS[name], gear_m_per_rev=MEASURED_GEARS), circuit, density)
    return on_asphalt(winged, GRIP.get(circuit, 1.0))
