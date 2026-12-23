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
    "Melbourne": ((-0.54, 0.089, 70), (0.0, 0.068, 70), (0.19, 0.056, 70)),
    "Suzuka": ((-0.6, 0.095, 70), (0.0, 0.072, 70), (0.24, 0.06, 70)),
    "Sakhir": ((-0.74, 0.132, 35), (0.0, 0.108, 43), (0.26, 0.094, 52)),
    "Jeddah": ((-0.49, 0.142, 70), (0.0, 0.121, 70), (0.16, 0.108, 70)),
    "Monaco": ((-0.18, 0.045, 70), (0.0, 0.032, 70), (0.79, 0.025, 70)),
    "Catalunya": ((-0.57, 0.151, 70), (0.0, 0.127, 70), (0.26, 0.112, 70)),
    "Montreal": ((-0.17, 0.042, 70), (0.0, 0.03, 70), (0.79, 0.025, 70)),
    "Spielberg": ((-0.49, 0.095, 58), (0.0, 0.074, 61), (0.12, 0.064, 68)),
    "Silverstone": ((-0.23, 0.098, 70), (0.0, 0.082, 70), (0.73, 0.062, 70)),
    "Spa": ((-0.24, 0.099, 65), (0.0, 0.082, 70), (1.06, 0.055, 70)),
    "Budapest": ((-0.74, 0.074, 70), (0.0, 0.056, 70), (0.26, 0.046, 70)),
    "Monza": ((-0.7, 0.044, 70), (0.0, 0.034, 70), (0.21, 0.029, 70)),
    "Baku": ((-0.21, 0.085, 70), (0.0, 0.068, 70), (1.18, 0.063, 70)),
    "Singapore": ((-0.98, 0.077, 70), (0.0, 0.062, 70), (0.32, 0.052, 70)),
    "Austin": ((-0.2, 0.089, 70), (0.0, 0.078, 70), (0.89, 0.059, 70)),
    "YasMarina": ((-0.61, 0.135, 70), (0.0, 0.104, 70), (0.19, 0.088, 70)),
    "Shanghai": ((-0.26, 0.068, 70), (0.0, 0.057, 70), (0.9, 0.044, 70)),
    "MexicoCity": ((-0.76, 0.076, 70), (0.0, 0.058, 70), (0.99, 0.042, 70)),
    "SaoPaulo": ((-0.19, 0.092, 63), (0.0, 0.078, 70), (0.6, 0.063, 70)),
    "Imola": ((-0.09, 0.085, 66), (0.0, 0.066, 70), (0.58, 0.056, 70)),
    "Lusail": ((-0.61, 0.069, 70), (0.0, 0.062, 70), (0.31, 0.055, 70)),
    "Miami": ((-0.64, 0.1, 70), (0.0, 0.077, 70), (0.21, 0.063, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.16, 0.083, 70), (0.0, 0.073, 70), (0.49, 0.064, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
