"""What the pit wall expects of the 2025 tyres at each circuit. Written by tools/make_tyre_plans.py: do not edit the table.

It describes the simulated tyres (car/compounds.py), so that the strategy fits the race they are used in. Where those are
wrong, so is this: the C5 lasts far too long in Montreal, and twelve circuits rest on no race (tools/check_tyres.py).
"""
from __future__ import annotations

from dataclasses import replace

from .strategy import PACES, StintModel

# soft, medium, hard: (s a lap slower than a new medium, s a lap lost per lap of age, laps until it falls off)
PLANS = {
    "Melbourne": ((-0.45, 0.076, 70), (0.0, 0.061, 70), (0.15, 0.052, 70)),
    "Suzuka": ((-0.4, 0.07, 70), (0.0, 0.062, 70), (0.19, 0.054, 70)),
    "Sakhir": ((-0.62, 0.139, 32), (0.0, 0.117, 40), (0.28, 0.098, 46)),
    "Jeddah": ((-0.4, 0.088, 70), (0.0, 0.073, 70), (0.12, 0.063, 70)),
    "Monaco": ((-0.15, 0.047, 70), (0.0, 0.033, 70), (0.73, 0.017, 51)),
    "Catalunya": ((-0.4, 0.086, 70), (0.0, 0.076, 70), (0.18, 0.068, 70)),
    "Montreal": ((-0.16, 0.034, 69), (0.0, 0.022, 53), (0.75, 0.017, 61)),
    "Spielberg": ((-0.51, 0.084, 45), (0.0, 0.065, 50), (0.17, 0.053, 52)),
    "Silverstone": ((-0.13, 0.091, 70), (0.0, 0.081, 70), (0.48, 0.071, 70)),
    "Spa": ((-0.17, 0.093, 65), (0.0, 0.079, 70), (0.84, 0.059, 70)),
    "Budapest": ((-0.58, 0.085, 70), (0.0, 0.068, 70), (0.2, 0.058, 70)),
    "Monza": ((-0.7, 0.031, 70), (0.0, 0.02, 49), (0.22, 0.015, 48)),
    "Baku": ((-0.21, 0.071, 70), (0.0, 0.051, 70), (1.01, 0.041, 70)),
    "Singapore": ((-0.77, 0.074, 70), (0.0, 0.054, 70), (0.27, 0.043, 70)),
    "Austin": ((-0.16, 0.068, 70), (0.0, 0.06, 70), (0.78, 0.047, 70)),
    "YasMarina": ((-0.4, 0.109, 70), (0.0, 0.094, 70), (0.13, 0.083, 70)),
    "Shanghai": ((-0.24, 0.056, 70), (0.0, 0.046, 70), (0.76, 0.034, 70)),
    "MexicoCity": ((-0.78, 0.033, 70), (0.0, 0.019, 47), (1.09, 0.002, 37)),
    "SaoPaulo": ((-0.14, 0.054, 70), (0.0, 0.048, 70), (0.43, 0.043, 70)),
    "Imola": ((-0.12, 0.05, 70), (0.0, 0.037, 70), (0.59, 0.025, 70)),
    "Lusail": ((-0.45, 0.086, 70), (0.0, 0.076, 70), (0.21, 0.066, 70)),
    "Miami": ((-0.59, 0.055, 70), (0.0, 0.042, 70), (0.2, 0.034, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.1, 0.088, 70), (0.0, 0.079, 70), (0.37, 0.07, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
