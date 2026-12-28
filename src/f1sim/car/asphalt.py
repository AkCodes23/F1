"""How much grip the asphalt of each circuit gives: GRIP["Shanghai"] = 1.07 times the average circuit.

Fitted [F] with tools/fit_asphalt.py to the slowest speeds of the best real qualifying lap (OpenF1) in up to 12 corners per circuit. Lap times were
not used, so they check it. A car that is too fast in the slow corners of a circuit is too fast in the fast ones too, more often
than chance allows (F = 1.9 with 22 and 166 degrees of freedom, p = 0.01); that common part is what is fitted here. Corners of one circuit
still differ by 10%, so a value is shrunk towards 1 and good to about 0.04. It stands for all that a whole circuit has in common: asphalt, rubber, the
temperature on the day and errors in the width of the road. How the asphalt wears tyres is another number, `road` of car/compounds.py.
"""
from __future__ import annotations

from dataclasses import replace

from .dynamic import DynamicCar

GRIP: dict[str, float] = {
    "Monza": 1.008, "Silverstone": 1.018, "Spa": 1.059, "Suzuka": 1.008, "Melbourne": 0.948, "Catalunya": 0.998,
    "Budapest": 1.005, "Spielberg": 1.089, "Sakhir": 0.947, "YasMarina": 0.990, "Montreal": 1.017, "Austin": 1.019,
    "Monaco": 1.029, "Singapore": 1.007, "Jeddah": 0.968, "Baku": 0.967, "Shanghai": 1.057, "MexicoCity": 0.962,
    "SaoPaulo": 0.969, "Imola": 0.992, "Lusail": 1.044, "Miami": 0.927, "Zandvoort": 0.992,
}  # Las Vegas has no road yet


def on_asphalt(car: DynamicCar, share: float) -> DynamicCar:
    """`car` with `share` of its tyre forces. The load term shrinks with the rest, so every wheel load loses alike."""
    return replace(car, mu_front=car.mu_front * share, mu_rear=car.mu_rear * share, mu_load=car.mu_load * share)
