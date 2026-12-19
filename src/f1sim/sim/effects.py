"""The one interface through which optional physics (ride height, weather, power unit...) joins a BatchSim.

BatchSim(..., effects=[a, b]) calls, for every control step and in the order given:
    effect.before(sim, cond, actions)          change `cond` (columns: dynamics.COND) in place; multiply factors,
                                               add to extra_mass, slope, bank and heave, never assign
    effect.after(sim, actions, active)         read sim.force (columns: dynamics.FORCE) and move own state on
and, when car c is placed on the track:
    effect.renew(sim, c)
`cond` is a copy made for this step, so nothing has to be undone. State lives in the effect, as arrays over cars.
`channels()` lists what the effect adds to the telemetry.
"""
from __future__ import annotations

import numpy as np


class Effect:
    def bind(self, sim) -> None:
        """Called once, before any car is placed: the moment to make arrays of the right size."""

    def renew(self, sim, c: int) -> None:
        pass

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        pass

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        pass

    def channels(self) -> tuple:
        """telemetry.Channel objects; their `read` gets a telemetry.Step, with the BatchSim in `.sim`."""
        return ()
