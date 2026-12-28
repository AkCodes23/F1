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
    "Melbourne": ((-0.31, 0.078, 70), (0.0, 0.06, 70), (0.1, 0.049, 70)),
    "Suzuka": ((-0.32, 0.073, 70), (0.0, 0.056, 70), (0.15, 0.046, 70)),
    "Sakhir": ((-0.4, 0.134, 41), (0.0, 0.112, 50), (0.23, 0.088, 54)),
    "Jeddah": ((-0.3, 0.12, 70), (0.0, 0.098, 70), (0.1, 0.085, 70)),
    "Monaco": ((-0.09, 0.05, 70), (0.0, 0.037, 70), (0.38, 0.028, 70)),
    "Catalunya": ((-0.28, 0.123, 70), (0.0, 0.102, 70), (0.13, 0.088, 70)),
    "Montreal": ((-0.05, 0.046, 70), (0.0, 0.035, 70), (0.39, 0.027, 70)),
    "Spielberg": ((-0.2, 0.099, 61), (0.0, 0.079, 61), (0.06, 0.066, 64)),
    "Silverstone": ((-0.1, 0.097, 70), (0.0, 0.083, 70), (0.37, 0.063, 70)),
    "Spa": ((-0.09, 0.09, 66), (0.0, 0.076, 70), (0.52, 0.048, 70)),
    "Budapest": ((-0.38, 0.073, 70), (0.0, 0.055, 70), (0.13, 0.045, 70)),
    "Monza": ((-0.34, 0.044, 70), (0.0, 0.034, 70), (0.1, 0.029, 70)),
    "Baku": ((-0.15, 0.09, 70), (0.0, 0.067, 70), (0.71, 0.049, 70)),
    "Singapore": ((-0.46, 0.062, 70), (0.0, 0.048, 70), (0.16, 0.038, 70)),
    "Austin": ((-0.09, 0.086, 70), (0.0, 0.077, 70), (0.48, 0.051, 70)),
    "YasMarina": ((-0.39, 0.141, 70), (0.0, 0.11, 70), (0.12, 0.092, 70)),
    "Shanghai": ((-0.12, 0.073, 70), (0.0, 0.06, 70), (0.4, 0.045, 70)),
    "MexicoCity": ((-0.4, 0.075, 70), (0.0, 0.057, 70), (0.51, 0.039, 70)),
    "SaoPaulo": ((-0.08, 0.088, 62), (0.0, 0.075, 69), (0.34, 0.058, 70)),
    "Imola": ((-0.02, 0.076, 50), (0.0, 0.059, 62), (0.24, 0.046, 64)),
    "Lusail": ((-0.34, 0.087, 70), (0.0, 0.077, 70), (0.17, 0.069, 70)),
    "Miami": ((-0.37, 0.099, 70), (0.0, 0.078, 70), (0.13, 0.063, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.12, 0.136, 70), (0.0, 0.124, 70), (0.58, 0.08, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
