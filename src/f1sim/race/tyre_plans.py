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
    "Melbourne": ((-0.32, 0.09, 70), (0.0, 0.069, 70), (0.1, 0.057, 70)),
    "Suzuka": ((-0.32, 0.064, 70), (0.0, 0.051, 70), (0.16, 0.04, 70)),
    "Sakhir": ((-0.4, 0.151, 48), (0.0, 0.12, 55), (0.14, 0.099, 63)),
    "Jeddah": ((-0.3, 0.122, 70), (0.0, 0.101, 70), (0.1, 0.088, 70)),
    "Monaco": ((-0.05, 0.044, 70), (0.0, 0.034, 70), (0.42, 0.025, 70)),
    "Catalunya": ((-0.32, 0.109, 70), (0.0, 0.087, 70), (0.14, 0.071, 70)),
    "Montreal": ((-0.06, 0.053, 70), (0.0, 0.04, 70), (0.32, 0.03, 70)),
    "Spielberg": ((-0.22, 0.118, 70), (0.0, 0.095, 70), (0.07, 0.081, 70)),
    "Silverstone": ((-0.1, 0.088, 70), (0.0, 0.074, 70), (0.38, 0.056, 70)),
    "Spa": ((-0.1, 0.103, 70), (0.0, 0.087, 70), (0.56, 0.051, 70)),
    "Budapest": ((-0.4, 0.067, 70), (0.0, 0.052, 70), (0.14, 0.041, 70)),
    "Monza": ((-0.3, 0.063, 70), (0.0, 0.048, 70), (0.13, 0.037, 70)),
    "Baku": ((-0.04, 0.088, 70), (0.0, 0.069, 70), (0.46, 0.051, 70)),
    "Singapore": ((-0.43, 0.06, 70), (0.0, 0.046, 70), (0.15, 0.037, 70)),
    "Austin": ((-0.11, 0.07, 70), (0.0, 0.059, 70), (0.55, 0.032, 70)),
    "YasMarina": ((-0.41, 0.149, 70), (0.0, 0.115, 70), (0.12, 0.096, 70)),
    "Shanghai": ((-0.12, 0.074, 70), (0.0, 0.062, 70), (0.42, 0.045, 70)),
    "MexicoCity": ((-0.39, 0.077, 70), (0.0, 0.058, 70), (0.53, 0.035, 70)),
    "SaoPaulo": ((-0.1, 0.086, 62), (0.0, 0.071, 68), (0.34, 0.056, 70)),
    "Imola": ((-0.03, 0.08, 70), (0.0, 0.062, 70), (0.25, 0.047, 70)),
    "Lusail": ((-0.39, 0.061, 70), (0.0, 0.05, 70), (0.19, 0.041, 70)),
    "Miami": ((-0.36, 0.106, 70), (0.0, 0.081, 70), (0.12, 0.067, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.14, 0.089, 70), (0.0, 0.075, 70), (0.47, 0.056, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
