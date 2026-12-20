"""The wings a team would bring to each circuit, measured from the drag in real laps.

    car = at_circuit(CARS["f1-2025-calibrated"], "Monza")

DRAG_AREA [M] comes from the full-throttle straights of one real qualifying lap per circuit (data/reference): power
625 kW at the wheels, what is left after acceleration, hills and rolling resistance is drag. Only the ratio of drag to
power is measured. The DRS gain was that of car/setup.py at the same wing level. Wind on that lap is in the numbers.
Good to about 0.03 m^2, a tenth in Monaco, Singapore and Zandvoort, where little of the lap is fast and straight, and in Imola,
where the samples scatter most. The eight circuits added later took the DRS gain of the wings that the air of the place asks for:
without that, Mexico City came out at 1.01, while its samples with the flap shut say 1.16. It would move Spielberg by 0.03.

Nothing about cornering was used, so two things check the wing model of car/setup.py instead of following from it:
downforce at Monza and Budapest against real cornering speeds (tests/test_wings.py), and how much drag DRS takes away:
14% at Monza and 29% in Budapest in the real laps, 12% and 25% here.
"""
from __future__ import annotations

import numpy as np

from .dynamic import AIR_DENSITY, DynamicCar
from .setup import DRAG_PER_LEVEL, FRONT_DRAG, REAR_DRAG, Setup, tuned

# m^2 with the flap shut, at AIR_DENSITY: thinner air on the day shows up here as a smaller area
DRAG_AREA: dict[str, float] = {
    "Monza": 1.06, "Silverstone": 1.22, "Spa": 1.21, "Suzuka": 1.47, "Melbourne": 1.25, "Catalunya": 1.58,
    "Budapest": 1.53, "Spielberg": 1.29, "Sakhir": 1.53, "YasMarina": 1.36, "Montreal": 1.37, "Austin": 1.48,
    "Monaco": 1.52, "Singapore": 1.50, "Jeddah": 1.26, "Baku": 1.23,
    "Shanghai": 1.39, "MexicoCity": 1.14, "SaoPaulo": 1.27, "Imola": 1.42, "Lusail": 1.43, "Miami": 1.25, "LasVegas": 1.08,
    "Zandvoort": 1.46,
}


def wing_level(car: DynamicCar, circuit: str, density: float = AIR_DENSITY) -> float:
    """Level of both wings (-1..1, see setup.py) that gives `car` the measured drag.

    `density` is the air the simulation will use there, in kg/m^3. In thinner air the same force needs more wing."""
    wanted = DRAG_AREA[circuit] * AIR_DENSITY / density / car.drag_area
    return float(np.clip((wanted - 1) / ((FRONT_DRAG + REAR_DRAG) * DRAG_PER_LEVEL), -1.0, 1.0))


def circuit_setup(car: DynamicCar, circuit: str, density: float = AIR_DENSITY) -> Setup:
    level = wing_level(car, circuit, density)
    return Setup(front_wing=level, rear_wing=level, brake_bias=car.brake_front)


def at_circuit(car: DynamicCar, circuit: str, density: float = AIR_DENSITY) -> DynamicCar:
    """`car` with the wings for `circuit`."""
    if not car.dynamic:
        raise ValueError("only a dynamic car has wings to change")
    return tuned(car, circuit_setup(car, circuit, density))
