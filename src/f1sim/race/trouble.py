"""What is wrong with each car, as its driver and its pit wall see it: grip left, a stop that cannot wait, a breakdown.

Reads the effects Damage and Pressures of the simulation. Without Damage nothing here has any influence.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.sim.damage import BRAKES, Damage
from f1sim.sim.pressure import Pressures

JUDGED_AT = 60.0     # m/s: the speed for which a driver judges lost downforce [E]
FLAT_CARE = 0.8      # share of what a flat tyre leaves that a driver dares to use: it may come off the rim [E]


class Trouble:
    def __init__(self, sim):
        self._sim = sim
        self.damage = next((e for e in sim.effects if isinstance(e, Damage)), None)
        self._pressures = next((e for e in sim.effects if isinstance(e, Pressures)), None)

    @property
    def flat_wheels(self) -> np.ndarray:
        """Which tyres are punctured, (cars, 4) in the order FL, FR, RL, RR, from the moment they start to lose gas."""
        if self.damage is None or self._pressures is None:
            return np.zeros((self._sim.n_cars, 4), dtype=bool)
        return self._pressures.punctured

    @property
    def flat(self) -> np.ndarray:
        """Cars with a punctured tyre."""
        return self.flat_wheels.any(axis=1)

    @property
    def must_stop(self) -> np.ndarray:
        """Cars that a pit stop would mend: a flat tyre, or a nose worth replacing."""
        if self.damage is None:
            return np.zeros(self._sim.n_cars, dtype=bool)
        return self.flat | (self.damage.nose >= max(self.damage.params.nose_worth, 1e-9))

    @property
    def broken_down(self) -> np.ndarray:
        return np.zeros(self._sim.n_cars, dtype=bool) if self.damage is None else self.damage.stopped

    def grip(self) -> np.ndarray:
        """Share of a whole car's grip at its worse axle. Weak brakes count as lost grip: the driver brakes earlier."""
        d, car = self.damage, self._sim.car
        if d is None:
            return np.ones(self._sim.n_cars)
        lift = 0.5 * AIR_DENSITY * car.lift_area * JUDGED_AT**2
        weight = car.mass * GRAVITY
        behind = car.cg_to_front / car.wheelbase
        shares = ((weight * (1 - behind), lift * car.aero_front, d.params.nose_loss * d.nose),
                  (weight * behind, lift * (1 - car.aero_front), d.params.floor_loss * d.floor))
        worn = 1 - d.suspension
        left = np.column_stack([(w + a * (1 - lost)) / (w + a) for w, a, lost in shares])
        left *= 1 - d.params.suspension_loss * np.column_stack([worn[:, :2].sum(axis=1), worn[:, 2:].sum(axis=1)]) / 2
        if self._pressures is not None:
            flat = self._pressures.punctured
            lost = self._pressures.params.flat_grip * np.column_stack([flat[:, :2].sum(axis=1), flat[:, 2:].sum(axis=1)])
            left *= (1 - lost) * np.where(flat.any(axis=1), FLAT_CARE, 1.0)[:, None]
        return left.min(axis=1) * np.where(d.failed[:, BRAKES], d.params.limp_brakes, 1.0)
