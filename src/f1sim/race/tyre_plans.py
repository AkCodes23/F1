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
    "Melbourne": ((-0.5, 0.072, 70), (0.0, 0.056, 70), (0.18, 0.046, 70)),
    "Suzuka": ((-0.53, 0.096, 70), (0.0, 0.079, 70), (0.24, 0.067, 70)),
    "Sakhir": ((-0.6, 0.134, 31), (0.0, 0.115, 39), (0.29, 0.095, 45)),
    "Jeddah": ((-0.51, 0.172, 70), (0.0, 0.145, 70), (0.33, 0.11, 70)),
    "Monaco": ((-0.13, 0.047, 70), (0.0, 0.036, 70), (0.66, 0.025, 70)),
    "Catalunya": ((-0.49, 0.144, 70), (0.0, 0.127, 70), (0.23, 0.115, 70)),
    "Montreal": ((-0.11, 0.041, 70), (0.0, 0.032, 70), (0.67, 0.027, 70)),
    "Spielberg": ((-0.42, 0.095, 55), (0.0, 0.077, 60), (0.14, 0.064, 64)),
    "Silverstone": ((-0.2, 0.097, 70), (0.0, 0.083, 70), (0.65, 0.065, 70)),
    "Spa": ((-0.2, 0.1, 67), (0.0, 0.084, 70), (0.95, 0.057, 70)),
    "Budapest": ((-0.66, 0.078, 70), (0.0, 0.06, 70), (0.23, 0.049, 70)),
    "Monza": ((-0.62, 0.045, 70), (0.0, 0.035, 70), (0.21, 0.028, 70)),
    "Baku": ((-0.19, 0.084, 70), (0.0, 0.066, 70), (1.18, 0.048, 70)),
    "Singapore": ((-0.75, 0.07, 70), (0.0, 0.055, 70), (0.27, 0.044, 70)),
    "Austin": ((-0.18, 0.102, 70), (0.0, 0.092, 70), (0.87, 0.075, 70)),
    "YasMarina": ((-0.5, 0.152, 70), (0.0, 0.127, 70), (0.16, 0.112, 70)),
    "Shanghai": ((-0.23, 0.07, 70), (0.0, 0.058, 70), (0.76, 0.043, 70)),
    "MexicoCity": ((-0.64, 0.078, 70), (0.0, 0.06, 70), (0.89, 0.038, 70)),
    "SaoPaulo": ((-0.17, 0.103, 70), (0.0, 0.089, 70), (0.53, 0.072, 70)),
    "Imola": ((-0.1, 0.079, 70), (0.0, 0.061, 70), (0.53, 0.047, 70)),
    "Lusail": ((-0.59, 0.077, 70), (0.0, 0.066, 70), (0.27, 0.06, 70)),
    "Miami": ((-0.58, 0.102, 70), (0.0, 0.077, 70), (0.18, 0.065, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.16, 0.121, 70), (0.0, 0.112, 70), (0.5, 0.097, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
