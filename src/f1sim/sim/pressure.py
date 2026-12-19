"""Tyre pressures and punctures: BatchSim(..., wearing=True, effects=[..., Pressures()]).

The gas in a tyre warms with its core, so pressure rises as the ideal gas law says [P]. `fit` sets how far a tyre is above
or below the best hot pressure; both cost grip. The usual loss of a cold tyre is already in the temperature curve of
car/condition.py, so grip is judged by the pressure the tyre would have at `hot_temp`, not by the pressure of the moment.

A punctured tyre empties over some seconds. It then carries little sideways force and drags. New tyres end it.
[R] published, [P] physics, [E] estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from .dynamics import COND
from .effects import Effect

ATMOSPHERE, KELVIN = 14.7, 273.15   # psi, K
GRIP_FRONT, GRIP_REAR, DRAG = COND["grip_front"], COND["grip_rear"], COND["drag"]
RANGE = 5.0                         # psi that a set-up may differ from the best pressure [E]


@dataclass(frozen=True)
class PressureParams:
    hot_front: float = 25.0         # psi at hot_temp [E]
    hot_rear: float = 23.0          # psi [E]
    hot_temp: float = 100.0         # C of the core
    width: float = 6.0              # psi away from the best at which `loss` is lost, growing with the square [E]
    loss: float = 0.04              # share of grip [E]
    flat_grip: float = 0.35         # share of an axle's grip lost with one empty tyre [E]
    flat_drag: float = 0.20         # more drag with one empty tyre [E]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value < 0 or (value == 0 and f.name in ("hot_front", "hot_rear", "width")):
                raise ValueError(f"{f.name} must be a number above zero")
        if min(self.hot_front, self.hot_rear) <= RANGE:
            raise ValueError(f"the best pressures must be above {RANGE} psi, which a set-up may take away")
        if self.loss >= 1 or self.flat_grip >= 0.5:
            raise ValueError("the losses must leave some grip")


@njit(cache=True)
def feel_pressure(cond, psi, gas, leak, driven, offset, best, core_front, core_rear, distance, hot_temp, width, loss,
                  flat_grip, flat_drag):
    """Fills `psi` and works the pressures into `cond`. New tyres are full and whole."""
    for c in range(len(cond)):
        if distance[c] < driven[c]:  # a pit stop since the last step
            gas[c], leak[c] = 1.0, 0.0
        driven[c] = distance[c]
        flat = 0.0                   # empty tyres of the car
        for i in range(2):
            warmth = ((core_front[c] if i == 0 else core_rear[c]) + KELVIN) / (hot_temp + KELVIN)
            gone = 0.0               # empty tyres of the axle
            for w in (2 * i, 2 * i + 1):
                hot = best[w] + offset[c, w]
                psi[c, w] = max((hot + ATMOSPHERE) * gas[c, w] * warmth - ATMOSPHERE, 0.0)
                empty = 1 - min(max(((hot + ATMOSPHERE) * gas[c, w] - ATMOSPHERE) / hot, 0.0), 1.0)
                gone += empty
                flat += empty
            wrong = 1 - loss * (offset[c, 2 * i] / width) ** 2
            cond[c, GRIP_FRONT if i == 0 else GRIP_REAR] *= wrong * (1 - flat_grip * gone)
        cond[c, DRAG] *= 1 + flat_drag * flat


@njit(cache=True)
def lose_gas(gas, leak, active, dt):
    for c in range(len(gas)):
        for w in range(4):
            if active[c] and leak[c, w] > 0:
                gas[c, w] *= np.exp(-leak[c, w] * dt)


class Pressures(Effect):
    """Arrays are (n_cars, 4): front left, front right, rear left, rear right."""

    def __init__(self, params: PressureParams = PressureParams()):
        self.params = params
        self._best = np.array([params.hot_front, params.hot_front, params.hot_rear, params.hot_rear])

    def bind(self, sim) -> None:
        if sim.condition is None:
            raise ValueError("tyre pressure needs a simulation with wearing=True")
        n = sim.n_cars
        self.offset = np.zeros((n, 4))            # psi above the best hot pressure, by set-up
        self.gas = np.ones((n, 4))                # share of the gas still inside
        self._leak = np.zeros((n, 4))             # 1/s
        self.psi = np.tile(self._best, (n, 1))
        self._driven = np.zeros(n)

    def fit(self, c, front: float = 0.0, rear: float = 0.0) -> None:
        """psi above (+) or below (-) the best hot pressure."""
        for name, value in (("front", front), ("rear", rear)):
            if not -RANGE <= value <= RANGE:      # also catches NaN
                raise ValueError(f"{name} must be within {RANGE} psi of the best pressure, got {value}")
        self.offset[c] = front, front, rear, rear

    def puncture(self, c: int, wheel: int, seconds: float = 8.0) -> None:
        """The tyre loses two thirds of its gas in this time."""
        if not (0 <= wheel < 4 and 0 < seconds < np.inf):
            raise ValueError("wheel must be 0 to 3 and seconds above zero")
        self._leak[c, wheel] = max(self._leak[c, wheel], 1 / seconds)

    @property
    def punctured(self) -> np.ndarray:
        return self._leak > 0

    def renew(self, sim, c) -> None:
        self.gas[c], self._leak[c], self._driven[c] = 1.0, 0.0, 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p, s = self.params, sim.condition.state
        feel_pressure(cond, self.psi, self.gas, self._leak, self._driven, self.offset, self._best, s.core_front, s.core_rear,
                      s.tyre_distance, p.hot_temp, p.width, p.loss, p.flat_grip, p.flat_drag)

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        lose_gas(self.gas, self._leak, active, sim.dt)

    def channels(self) -> tuple:
        from .telemetry import CORNERS, Channel
        return tuple(Channel(f"tyre_pressure_{c}", "tyres", "psi", f"pressure, {where}", lambda p, i=i: self.psi[:, i])
                     for i, (c, where) in enumerate(CORNERS.items()))
