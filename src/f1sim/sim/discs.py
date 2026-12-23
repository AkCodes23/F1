"""Four brake discs: BatchSim(..., wearing=True, effects=[..., Wheels(), ..., Discs()]).

car/condition.py heats one lump per axle. The mean of an axle stays exactly that; this effect works out how far its two discs
are apart, with the same equations [P]. Both calipers press equally hard, so on a straight the discs are equal. They part when
a tyre reaches what it can hold: the inner one in a corner then takes less, and its disc less heat (sim/brake_use.py).

Opt-in, because no public figure can check their size: cooling ducts and dirty air. These change the mean as well.
  * `fit(c, front, rear)`: ducts from -1 taped up to 1 wide open: more air to the discs, more drag;
  * `DiscParams(dirty_air=...)`: the wake of the car ahead brings the ducts less air, as it does the radiators (sim/cooling.py).
  * `DiscParams(thin_air=True)`: air that is less dense cools less [P]. No estimate in it, so the corrected car always has it.
Give it after whatever sets the slipstream, and after Wheels. Left out: a pull to one side when one disc is cold, and the heat
that a disc passes to its rim and tyre.

[P] physics, [E] estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from f1sim.car.condition_kernel import KELVIN

from .brake_use import brake_use, build_of
from .dynamics import COND, FORCE
from .effects import Effect
from .weather import sky_of
from .wheels import Wheels

DRAG = COND["drag"]
BRAKE_W = (FORCE["brake_front_w"], FORCE["brake_rear_w"])


@dataclass(frozen=True)
class DiscParams:
    dirty_air: float = 0.0        # share of the slipstream's drag saving that the ducts lose as airflow; 0.5 is believable [E]
    duct_air: float = 0.30        # more air to the discs with the ducts at 1, less at -1 [E]
    duct_drag: float = 0.006      # more drag with all ducts at 1, less at -1 [E]
    thin_air: bool = False        # the discs feel the density of the air; needs a Sky [P]

    def __post_init__(self):
        for name, high in (("dirty_air", 3.0), ("duct_air", 0.9), ("duct_drag", 0.1)):
            if not 0 <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between 0 and {high}, got {getattr(self, name)}")


@njit(cache=True)
def part_discs(apart, use, force, from_motor, disc, flow, v, active, table, dt):
    """Moves the difference between the left disc and its axle's mean on by one step, and the mean itself where the ducts
    get more or less air than car/condition.py counted with."""
    for c in range(len(v)):
        if not active[c] or table[c].neutral:
            continue
        p, airflow = table[c], abs(v[c]) ** 0.8
        for i in range(2):
            left, right = use[c, 2 * i], use[c, 2 * i + 1]
            uneven = 0.0
            if max(left, right) > 1.0:      # a tyre holds no more than its load allows, whatever its caliper does
                held_left, held_right = min(1.0 / left, 1.0), min(1.0 / right, 1.0)
                uneven = (held_left - held_right) / (held_left + held_right)
            power = max(force[c, BRAKE_W[i]] - (from_motor[c] if i == 1 else 0.0), 0.0)
            hot, cold = disc[i][c] + KELVIN, p.air_temp + KELVIN
            air = p.disc_air_cooling[i] * airflow
            still = p.disc_still_cooling[i]
            a = p.disc_heat_capacity[i] / dt
            loses = still + air * flow[c, i] + 4 * p.disc_radiation[i] * hot**3
            apart[c, i] = (a * apart[c, i] + power * uneven) / (a + loses)
            if flow[c, i] != 1.0:
                disc[i][c] -= (flow[c, i] - 1) * air * (hot - cold) / (a + loses)
            limit = disc[i][c] - p.air_temp
            apart[c, i] = min(max(apart[c, i], -max(limit, 0.0)), max(limit, 0.0))


class Discs(Effect):
    """`temp` is (n_cars, 4) in the order FL, FR, RL, RR; `duct` and `flow` are per axle."""

    def __init__(self, params: DiscParams = DiscParams()):
        self.params = params

    def bind(self, sim) -> None:
        if sim.condition is None:
            raise ValueError("brake discs need a simulation with wearing=True")
        n = sim.n_cars
        self._sim, self._build = sim, build_of(sim.car)
        self.duct, self.flow = np.zeros((n, 2)), np.ones((n, 2))   # -1 taped up .. 1 open; share of the usual air
        self.use = np.zeros((n, 4))                                # see sim/brake_use.py, in the last step
        self._apart = np.zeros((n, 2))                             # C, left disc minus the mean of its axle
        self._wheels = next((e for e in sim.effects if isinstance(e, Wheels)), None)
        self._even, self._cond = np.full((n, 2), 0.5), None
        self._sky = sky_of(sim) if self.params.thin_air else None

    def fit(self, c, front: float = 0.0, rear: float = 0.0) -> None:
        for name, value in (("front", front), ("rear", rear)):
            if not -1 <= value <= 1:         # also catches NaN
                raise ValueError(f"{name} must be between -1 and 1, got {value}")
        self.duct[c] = front, rear

    def renew(self, sim, c: int) -> None:
        self._apart[c], self.use[c], self.flow[c] = 0.0, 0.0, 1.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p = self.params
        self.flow = (1 + p.duct_air * self.duct) * (1.0 if self._sky is None else self._sky.weather.cooling)
        if p.dirty_air:
            self.flow *= np.maximum(1 - p.dirty_air * np.clip(1 - sim.cond[:, DRAG], 0.0, 1.0), 0.0)[:, None]  # the wake alone, not wind or thin air
        cond[:, DRAG] *= 1 + p.duct_drag * self.duct.mean(axis=1)
        self._cond = cond

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        s, out = sim.condition.state, sim.condition.outputs
        left = self._even if self._wheels is None else self._wheels._left
        brake_use(self.use, self._cond, sim.force, sim.last_pedal, sim.v, left, self._build)
        part_discs(self._apart, self.use, sim.force, out.ers_drive_power - out.ers_power, (s.disc_front, s.disc_rear),
                   self.flow, sim.v, active, sim.condition._table, sim.dt)

    @property
    def temp(self) -> np.ndarray:
        """C of every disc."""
        s = self._sim.condition.state
        return np.column_stack([s.disc_front + self._apart[:, 0], s.disc_front - self._apart[:, 0],
                                s.disc_rear + self._apart[:, 1], s.disc_rear - self._apart[:, 1]])

    def channels(self) -> tuple:
        from .telemetry import CORNERS, Channel
        return (*(Channel(f"brake_temp_{c}", "brakes", "C", f"disc temperature, {where}", lambda p, i=i: self.temp[:, i])
                  for i, (c, where) in enumerate(CORNERS.items())),
                *(Channel(f"brake_duct_{axle}", "set-up", "", f"{axle} brake ducts, -1 taped up to 1 open", lambda p, i=i: self.duct[:, i])
                  for i, axle in enumerate(("front", "rear"))))
