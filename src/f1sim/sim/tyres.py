"""Puts the cars on the tyres that Pirelli brought to their circuit in 2025 (car/compounds.py)."""
from __future__ import annotations

from f1sim.car.compounds import for_circuit

from .effects import Effect


class CircuitTyres(Effect):
    """Has to come before the weather and the power unit: both keep the parameters they find."""

    def bind(self, sim) -> None:
        if sim.condition is None:
            raise ValueError("tyres of a circuit need a simulation with wearing=True")
        for c, params in enumerate(sim.condition.car_params):
            sim.condition.set_params(c, for_circuit(sim.names[sim.track_id[c]], params))
