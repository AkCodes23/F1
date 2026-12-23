"""Temperature of the engine: BatchSim(..., wearing=True, effects=[Sky(), ..., Cooling()]).

One lump of coolant, oil and metal per car. The engine heats it with a share of the power it makes, the air through the
radiators cools it. Slow corners, hot days and driving right behind another car make it hotter; above `limit` the engine
protects itself with less power. `fit(c, opening)` sets how far the bodywork is opened: more air, more drag.

With `thin_air` the radiators feel how dense the air is [P]: in Mexico City, 2,200 m up, they lose a fifth of their cooling. The
brake discs do the same (sim/discs.py). The tyres would too, but their wear was fitted to races in the air of each circuit.

Give it after Sky (air temperature) and after whatever sets the slipstream. [P] physics, [E] estimate: teams publish
none of these numbers, so they were chosen to hold about 115 C at a normal racing speed and 25 C of air.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from .dynamics import COND, FORCE
from .effects import Effect
from .weather import sky_of

FULL_HEAT_AT = 60.0                 # m/s at which `radiator` holds
DRAG, POWER, ENGINE_W = COND["drag"], COND["power"], FORCE["engine_w"]
FLOW_LOSS = 0.5                     # share of the slipstream's drag saving that the radiators lose as airflow [E]


@dataclass(frozen=True)
class CoolingParams:
    heat_share: float = 0.32        # heat into the coolant per watt at the wheels [E]
    capacity: float = 9.0e4         # J/K, about 12 kg of liquids and the metal around them [E]
    radiator: float = 1.38e3        # W/K at FULL_HEAT_AT, grows with speed^0.8 [E]
    still: float = 1.5e2            # W/K of a standing car [E]
    start: float = 105.0            # C when a run starts [E]
    limit: float = 130.0            # C from which power is taken back [E]
    loss: float = 0.01              # share of power per C above the limit [E]
    least_power: float = 0.5        # share of power that is always left [E]
    opening_air: float = 0.15       # more cooling at opening 1, less at -1 [E]
    opening_drag: float = 0.015     # more drag at opening 1, less at -1 [E]
    dirty_air_temp: float = 0.0     # C intake-air rise per unit slipstream drag drop [E]
    thin_air: bool = False          # the radiators feel the density of the air; needs a Sky [P]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value < 0 or (f.name in ("capacity", "radiator", "still") and value == 0):
                raise ValueError(f"{f.name} must be a number above zero")
        if max(self.least_power, self.opening_air, self.opening_drag) > 1:
            raise ValueError("least_power, opening_air and opening_drag must be at most 1")
        if self.dirty_air_temp > 100:
            raise ValueError("dirty_air_temp must be at most 100 C")


@njit(cache=True)
def protect_engine(cond, flow, intake_rise, power, coolant, opening, limit, loss, least_power, opening_drag, dirty_air_temp):
    """Fills `flow` (air that reaches the radiators), `intake_rise` and `power`, and works them into `cond`."""
    for c in range(len(cond)):
        wake = min(max(1 - cond[c, DRAG], 0.0), 1.0)
        flow[c] = 1 - FLOW_LOSS * wake
        intake_rise[c] = dirty_air_temp * wake
        power[c] = min(max(1 - loss * max(coolant[c] - limit, 0.0), least_power), 1.0)
        cond[c, POWER] *= power[c]
        cond[c, DRAG] *= 1 + opening_drag * opening[c]


@njit(cache=True)
def heat_engine(coolant, active, v, force, flow, intake_rise, opening, table, dt, heat_share, capacity, radiator, still, opening_air, density):
    for c in range(len(coolant)):
        if not active[c]:
            continue
        through = (abs(v[c]) / FULL_HEAT_AT) ** 0.8 * flow[c] * (1 + opening_air * opening[c]) * density
        out = still + radiator * through
        goal = table[c].air_temp + intake_rise[c] + heat_share * max(force[c, ENGINE_W], 0.0) / out
        coolant[c] = goal + (coolant[c] - goal) * np.exp(-out * dt / capacity)  # exact for one step [P]


class Cooling(Effect):
    def __init__(self, params: CoolingParams = CoolingParams()):
        self.params = params

    def bind(self, sim) -> None:
        if sim.condition is None:
            raise ValueError("engine temperature needs a simulation with wearing=True")
        n = sim.n_cars
        self.coolant, self.opening = np.full(n, self.params.start), np.zeros(n)  # C; -1 closed to 1 open
        self._flow = np.ones(n)          # share of the free air that reaches the radiators
        self._intake_rise = np.zeros(n)  # C added to ambient air in dirty air
        self.power = np.ones(n)          # share of the engine's power that is left
        self._sky = sky_of(sim) if self.params.thin_air else None

    def fit(self, c, opening: float) -> None:
        if not -1 <= opening <= 1:       # also catches NaN
            raise ValueError(f"opening must be between -1 and 1, got {opening}")
        self.opening[c] = opening

    def renew(self, sim, c: int) -> None:
        self.coolant[c], self._flow[c], self._intake_rise[c], self.power[c] = self.params.start, 1.0, 0.0, 1.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p = self.params
        protect_engine(cond, self._flow, self._intake_rise, self.power, self.coolant, self.opening,
                       p.limit, p.loss, p.least_power, p.opening_drag, p.dirty_air_temp)

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        p, air = self.params, 1.0 if self._sky is None else self._sky.weather.cooling
        heat_engine(self.coolant, active, sim.v, sim.force, self._flow, self._intake_rise, self.opening,
                    sim.condition._table, sim.dt, p.heat_share, p.capacity, p.radiator, p.still, p.opening_air, air)

    def channels(self) -> tuple:
        from .telemetry import Channel
        return (Channel("engine_temp", "engine", "C", "coolant temperature", lambda p: self.coolant),
                Channel("engine_protection", "engine", "%", "power left by the engine's heat protection", lambda p: 100 * self.power),
                Channel("cooling_opening", "set-up", "", "bodywork openings, -1 closed to 1 open", lambda p: self.opening))
