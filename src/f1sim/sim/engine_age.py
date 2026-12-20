"""Old engines in a race: BatchSim(..., effects=[..., Damage(), ..., EngineAge(wear), Ride()]). Only seasons that count parts use it.

`wear`: 0 new .. 1 at the end of its life, per car, from race/components.py. An old engine is a little weaker and fails more often.
With every engine new it changes no power, only the risk. `stress()` says how hard the engines were used, for the next races.

Reported, without figures: Mercedes' engines lost power with age in 2021 and Honda's hardly any [R] (motorsport.com, "Why
Hamilton's fresh engine was a game changer"). So both sizes here are estimates [E].
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .cooling import Cooling
from .damage import ENGINE, Damage
from .dynamics import COND
from .effects import Effect

POWER_LOSS = 0.02            # share of the power gone at the end of life [E]
NEW_RISK, OLD_RISK = 0.4, 2.2  # failures per km against the mean over a life: 0.4 + 1.8 wear^2, whose mean is 1 [E]
USUAL_RPM = 10700.0          # rpm of ordinary use: races at Austin, Monza and Monaco then come to 1.00, 1.05 and 0.94 [M]
REV_POWER = 3.0              # wear per km grows so with the revs [E]
WARM_C, HEAT_WEAR = 115.0, 0.02  # C of the coolant above which it wears faster, and by how much per C [E]
POWER = COND["power"]


class EngineAge(Effect):
    def __init__(self, wear: Sequence[float]):
        self.wear = np.array(wear, dtype=float)
        if not ((self.wear >= 0) & (self.wear <= 1)).all():
            raise ValueError("wear must be between 0 and 1")

    def bind(self, sim) -> None:
        if self.wear.shape != (sim.n_cars,):
            raise ValueError(f"wear must have one number for each of the {sim.n_cars} cars")
        find = lambda kind: next((e for e in sim.effects if isinstance(e, kind)), None)
        self._damage, self._cooling = find(Damage), find(Cooling)
        self._power = 1 - POWER_LOSS * self.wear
        self._km, self._hard = np.zeros(sim.n_cars), np.zeros(sim.n_cars)

    def renew(self, sim, c: int) -> None:
        """Effects are renewed in their order, so Damage has drawn this car's luck by now."""
        self._km[c] = self._hard[c] = 0.0
        if self._damage is not None:
            self._damage.hasten(c, ENGINE, NEW_RISK + (OLD_RISK - NEW_RISK) * self.wear[c] ** 2)

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        cond[:, POWER] *= self._power

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        km = active * np.abs(sim.v) * sim.dt / 1000
        heat = 0.0 if self._cooling is None else np.maximum(self._cooling.coolant - WARM_C, 0.0)
        self._km += km
        self._hard += km * (sim.rpm / USUAL_RPM) ** REV_POWER * (1 + HEAT_WEAR * heat)

    def stress(self) -> np.ndarray:
        """Wear per km against ordinary use; 1 for a car that has not moved."""
        return np.where(self._km > 0.1, self._hard / np.maximum(self._km, 1e-9), 1.0)
