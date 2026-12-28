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
    "Melbourne": ((-0.29, 0.088, 70), (0.0, 0.068, 70), (0.09, 0.057, 70)),
    "Suzuka": ((-0.31, 0.09, 70), (0.0, 0.072, 70), (0.14, 0.06, 70)),
    "Sakhir": ((-0.35, 0.132, 35), (0.0, 0.109, 42), (0.13, 0.092, 50)),
    "Jeddah": ((-0.27, 0.125, 70), (0.0, 0.104, 70), (0.09, 0.091, 70)),
    "Monaco": ((-0.09, 0.045, 70), (0.0, 0.032, 70), (0.38, 0.025, 70)),
    "Catalunya": ((-0.31, 0.15, 70), (0.0, 0.128, 70), (0.15, 0.113, 70)),
    "Montreal": ((-0.05, 0.042, 70), (0.0, 0.032, 70), (0.36, 0.027, 70)),
    "Spielberg": ((-0.22, 0.094, 56), (0.0, 0.074, 61), (0.05, 0.063, 67)),
    "Silverstone": ((-0.11, 0.097, 70), (0.0, 0.082, 70), (0.38, 0.063, 70)),
    "Spa": ((-0.11, 0.099, 65), (0.0, 0.082, 70), (0.52, 0.053, 70)),
    "Budapest": ((-0.4, 0.074, 70), (0.0, 0.056, 70), (0.13, 0.046, 70)),
    "Monza": ((-0.35, 0.044, 70), (0.0, 0.034, 70), (0.1, 0.028, 70)),
    "Baku": ((-0.1, 0.088, 70), (0.0, 0.069, 70), (0.7, 0.048, 70)),
    "Singapore": ((-0.52, 0.081, 70), (0.0, 0.062, 70), (0.14, 0.052, 70)),
    "Austin": ((-0.1, 0.088, 70), (0.0, 0.078, 70), (0.58, 0.044, 70)),
    "YasMarina": ((-0.32, 0.125, 55), (0.0, 0.098, 61), (0.1, 0.082, 67)),
    "Shanghai": ((-0.12, 0.07, 70), (0.0, 0.059, 70), (0.45, 0.045, 70)),
    "MexicoCity": ((-0.38, 0.076, 70), (0.0, 0.058, 70), (0.51, 0.037, 70)),
    "SaoPaulo": ((-0.09, 0.092, 63), (0.0, 0.078, 70), (0.32, 0.06, 70)),
    "Imola": ((-0.08, 0.096, 61), (0.0, 0.07, 70), (0.28, 0.054, 70)),
    "Lusail": ((-0.35, 0.071, 70), (0.0, 0.062, 70), (0.27, 0.044, 70)),
    "Miami": ((-0.31, 0.099, 70), (0.0, 0.077, 70), (0.1, 0.064, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.08, 0.115, 70), (0.0, 0.105, 70), (0.29, 0.089, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
