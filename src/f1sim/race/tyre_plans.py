"""What the pit wall expects of the 2025 tyres at each circuit. Written by tools/make_tyre_plans.py: do not edit the table.

It describes the simulated tyres (car/compounds.py), so that the strategy fits the race they are used in. Where those are
wrong, so is this: the C5 lasts far too long in Montreal, and twelve circuits rest on no race (tools/check_tyres.py).
"""
from __future__ import annotations

from dataclasses import replace

from .strategy import PACES, StintModel

# soft, medium, hard: (s a lap slower than a new medium, s a lap lost per lap of age, laps until it falls off)
PLANS = {
    "Melbourne": ((-0.48, 0.085, 70), (0.0, 0.067, 70), (0.17, 0.057, 70)),
    "Suzuka": ((-0.46, 0.117, 70), (0.0, 0.104, 70), (0.21, 0.094, 70)),
    "Sakhir": ((-0.59, 0.136, 32), (0.0, 0.116, 39), (0.28, 0.096, 46)),
    "Jeddah": ((-0.69, 0.17, 70), (0.0, 0.121, 70), (0.15, 0.109, 70)),
    "Monaco": ((-0.14, 0.053, 70), (0.0, 0.039, 70), (0.67, 0.028, 70)),
    "Catalunya": ((-0.48, 0.138, 70), (0.0, 0.12, 70), (0.23, 0.107, 70)),
    "Montreal": ((-0.12, 0.04, 70), (0.0, 0.031, 70), (0.77, 0.024, 70)),
    "Spielberg": ((-0.46, 0.083, 44), (0.0, 0.068, 51), (0.12, 0.06, 59)),
    "Silverstone": ((-0.17, 0.135, 70), (0.0, 0.121, 70), (0.56, 0.104, 70)),
    "Spa": ((-0.22, 0.106, 70), (0.0, 0.087, 70), (0.91, 0.06, 70)),
    "Budapest": ((-0.63, 0.098, 70), (0.0, 0.076, 70), (0.22, 0.064, 70)),
    "Monza": ((-0.71, 0.041, 70), (0.0, 0.029, 70), (0.2, 0.026, 70)),
    "Baku": ((-0.15, 0.073, 70), (0.0, 0.058, 70), (1.03, 0.046, 70)),
    "Singapore": ((-0.72, 0.073, 70), (0.0, 0.057, 70), (0.23, 0.048, 70)),
    "Austin": ((-0.19, 0.105, 70), (0.0, 0.093, 70), (0.88, 0.071, 70)),
    "YasMarina": ((-0.49, 0.154, 70), (0.0, 0.13, 70), (0.16, 0.115, 70)),
    "Shanghai": ((-0.24, 0.057, 70), (0.0, 0.047, 70), (0.76, 0.035, 70)),
    "MexicoCity": ((-0.68, 0.04, 70), (0.0, 0.033, 70), (1.03, 0.02, 70)),
    "SaoPaulo": ((-0.17, 0.085, 70), (0.0, 0.076, 70), (0.56, 0.057, 70)),
    "Imola": ((-0.1, 0.05, 70), (0.0, 0.039, 70), (0.56, 0.028, 70)),
    "Lusail": ((-0.53, 0.148, 70), (0.0, 0.13, 70), (0.24, 0.117, 70)),
    "Miami": ((-0.59, 0.056, 70), (0.0, 0.042, 70), (0.2, 0.034, 70)),
    "LasVegas": ((-0.52, 0.043, 70), (0.0, 0.033, 70), (0.19, 0.027, 70)),
    "Zandvoort": ((-0.13, 0.163, 70), (0.0, 0.15, 70), (0.44, 0.135, 70)),
}


def stint_model(track: str, base: float) -> StintModel:
    """`base`: s of a dry lap on new mediums without fuel. Warm-up laps and the two wet tyres are as for any circuit."""
    slicks = (replace(pace, offset=offset, wear=wear, life=float(life)) for pace, (offset, wear, life) in zip(PACES, PLANS[track]))
    return StintModel(base=base, paces=(*slicks, *PACES[3:]))
