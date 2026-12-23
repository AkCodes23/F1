"""A foot that errs: rule drivers press the brake a little harder or softer than they mean to, and lock a wheel now and then.

The plan of the expert (sim/expert.py) knows axles, not wheels, so the inner front tyre, light on the way into a corner, is at
times asked for more than it holds. So a driver here first eases the pedal to `margin` of what the lightest tyre holds, as a real one does
by feel. Nobody hits a pedal force exactly: every time a driver goes to the brakes the pressure is off by a random share, which
fades as the driver feels the car slow. A wheel locks (sim/flat_spots.py with brake_locks) when a high press meets a light tyre.
The driver feels it after a moment and lets go a little.

[E] all of it: no public count of lock-ups was found. The sizes are set so that a lock-up is a mistake, not a habit:
3 in 72 laps of Monza and 32 in 72 of Spielberg (3 races of 8 cars and 3 laps each), with flat spots of 0.01 at most.
Opt-in, `Realism(lock_ups=True)`. Trained models and people keep their own pedal; their brakes are aided instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ONSET = 0.05                # pedal at which a braking begins, and below which it has ended
FELT = 0.5                  # share of standing still from which a driver notices a wheel [E]


@dataclass(frozen=True)
class PedalParams:
    margin: float = 0.85         # share of what the lightest worked tyre holds that a driver dares to ask for [E]
    spread: float = 0.05         # standard deviation of the press, share of what was meant, for the average driver [E]
    unsteadiest: float = 1.4     # times that for the least skilled; the most skilled has 0.6 [E]
    fades_s: float = 0.8         # s in which an error shrinks to a third [E]
    reaction_s: float = 0.2      # s from a locked wheel to the foot [E]
    release: float = 0.35        # share of the pressure let go, which comes back in `fades_s` [E]

    def __post_init__(self):
        for name, high in (("margin", 1.0), ("spread", 0.5), ("unsteadiest", 3.0), ("fades_s", 10.0), ("reaction_s", 2.0), ("release", 1.0)):
            if not 0 <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between 0 and {high}, got {getattr(self, name)}")
        if self.fades_s == 0 or self.margin == 0:
            raise ValueError("fades_s and margin must be above zero")


class PedalFeel:
    """`apply` once per step to what the drivers want. `lock_ups`: moments a wheel of each car began to stand still."""

    def __init__(self, race, spots, params: PedalParams = PedalParams()):
        """`spots`: the FlatSpots of the race, made with brake_locks."""
        n = race.sim.n_cars
        self._race, self._spots, self.params = race, spots, params
        self._rng = np.random.default_rng([race.seed, 7])
        self.spread = params.spread * self._rng.uniform(0.6, params.unsteadiest, n)
        self._error, self._braking = np.zeros(n), np.zeros(n, dtype=bool)
        self._locked_s, self._locked = np.zeros(n), np.zeros(n, dtype=bool)
        self.lock_ups = np.zeros(n, dtype=np.int64)

    def apply(self, actions: np.ndarray, who: np.ndarray) -> np.ndarray:
        """`who` (bool per car): drivers with such a foot. The others get brakes that let go in time."""
        p, dt, pedal = self.params, self._race.sim.dt, actions[:, 1]
        self._spots.aided = ~who
        braking = pedal < -ONSET
        begins = braking & ~self._braking
        drawn = np.clip(self._rng.normal(size=len(pedal)), -3, 3) * self.spread  # drawn for all, so that no car changes another's
        self._error = np.where(begins, drawn, self._error * np.exp(-dt / p.fades_s))
        self._braking = braking
        self._react(dt)
        out = actions.copy()
        out[:, 1] = np.where(who & braking, np.clip(self._eased(pedal) * (1 + self._error), -1.0, 0.0), pedal)
        return out

    def _eased(self, pedal: np.ndarray) -> np.ndarray:
        """`pedal`, no deeper than `margin` of what the lightest worked tyre holds."""
        return np.maximum(pedal, -self.params.margin / np.maximum(self._spots.at_full_pedal().max(axis=1), 1e-3))

    def _react(self, dt: float) -> None:
        p, locked = self.params, self._spots.locked.max(axis=1) > FELT
        self.lock_ups += locked & ~self._locked
        self._locked = locked
        self._locked_s = np.where(locked, self._locked_s + dt, 0.0)
        self._error = np.where(self._locked_s >= p.reaction_s, np.minimum(self._error, -p.release), self._error)
