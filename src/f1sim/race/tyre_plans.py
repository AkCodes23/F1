"""What the pit wall expects of the 2025 tyres at each circuit. Written by tools/make_tyre_plans.py: do not edit the table.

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
    "Melbourne": ((-0.54, 0.088, 70), (0.0, 0.068, 70), (0.18, 0.056, 70)),
    "Suzuka": ((-0.63, 0.104, 70), (0.0, 0.085, 70), (0.3, 0.071, 70)),
    "Sakhir": ((-0.72, 0.133, 34), (0.0, 0.109, 41), (0.26, 0.095, 51)),
    "Jeddah": ((-0.67, 0.165, 70), (0.0, 0.121, 70), (0.16, 0.108, 70)),
    "Monaco": ((-0.14, 0.044, 70), (0.0, 0.034, 70), (0.76, 0.024, 70)),
    "Catalunya": ((-0.47, 0.12, 70), (0.0, 0.104, 70), (0.23, 0.09, 70)),
    "Montreal": ((-0.17, 0.044, 70), (0.0, 0.032, 70), (0.76, 0.026, 70)),
    "Spielberg": ((-0.47, 0.095, 57), (0.0, 0.075, 60), (0.15, 0.062, 64)),
    "Silverstone": ((-0.23, 0.099, 70), (0.0, 0.084, 70), (0.73, 0.064, 70)),
    "Spa": ((-0.23, 0.101, 67), (0.0, 0.084, 70), (1.04, 0.056, 70)),
    "Budapest": ((-0.7, 0.074, 70), (0.0, 0.057, 70), (0.25, 0.046, 70)),
    "Monza": ((-0.68, 0.044, 70), (0.0, 0.034, 70), (0.23, 0.027, 70)),
    "Baku": ((-0.26, 0.088, 70), (0.0, 0.066, 70), (1.19, 0.058, 70)),
    "Singapore": ((-0.87, 0.081, 70), (0.0, 0.062, 70), (0.3, 0.05, 70)),
    "Austin": ((-0.18, 0.087, 70), (0.0, 0.077, 70), (0.81, 0.063, 70)),
    "YasMarina": ((-0.61, 0.132, 70), (0.0, 0.102, 70), (0.19, 0.086, 70)),
    "Shanghai": ((-0.28, 0.072, 70), (0.0, 0.058, 70), (0.87, 0.044, 70)),
    "MexicoCity": ((-0.74, 0.076, 70), (0.0, 0.059, 70), (1.01, 0.039, 70)),
    "SaoPaulo": ((-0.17, 0.094, 61), (0.0, 0.08, 68), (0.58, 0.063, 70)),
    "Imola": ((-0.07, 0.073, 65), (0.0, 0.058, 70), (0.56, 0.045, 70)),
    "Lusail": ((-0.63, 0.077, 70), (0.0, 0.065, 70), (0.3, 0.057, 70)),
    "Miami": ((-0.63, 0.1, 70), (0.0, 0.077, 70), (0.21, 0.063, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.2, 0.11, 70), (0.0, 0.097, 70), (0.71, 0.067, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
