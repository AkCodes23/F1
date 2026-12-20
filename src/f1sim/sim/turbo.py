"""The turbo's answer after time off the throttle: BatchSim(..., effects=[..., PowerUnit(), Turbo(), Ride()]).

Off the throttle little exhaust reaches the turbine, the compressor slows and boost is missing when the throttle opens.
In the cars of 2014 to 2025 the MGU-H drives the turbo meanwhile, so the delay was "effectively eliminated" [R][1]: expect
thousandths of a second a lap. With `held=0` it shows what such a car would be like without an MGU-H.

Missing boost takes power from the combustion engine only. The electric motor cannot fill the gap: these drivers already
use all it may give at full throttle, and where they save it the plan would have to change [E].

[R] published, [E] estimate. No time constant is published.
[1] gpfans.com/en/f1-news/1076424 "F1 2026 Regulations: What has happened to the MGU-H?"
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from .dynamics import COND
from .effects import Effect
from .telemetry import Channel

POWER = COND["power"]


@dataclass(frozen=True)
class TurboParams:
    engine_share: float = 0.85     # of the power at the wheels that is combustion: 600 of about 720 kW [E]
    without_boost: float = 0.45    # share of the engine's power left with the turbo at rest [E]
    held: float = 0.90             # share of the turbo's speed that the MGU-H keeps up [E]
    slows_s: float = 1.5           # s off the throttle until most of the rest is gone [E]
    answers_s: float = 0.20        # s at full throttle until most of it is back [E]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value < 0 or (f.name.endswith("_s") and value == 0):
                raise ValueError(f"{f.name} must be a number above zero, got {value}")
        if max(self.engine_share, self.without_boost, self.held) > 1:
            raise ValueError("shares must be at most 1")


@njit(cache=True)
def spool(boost, cond, pedal, dt, held, slow, quick, worth):
    """The boost moves towards what the throttle asks for, and the step gets its mean. At part throttle less boost is wanted,
    so only what is missing against that costs power. `slow`, `quick`: share of the way still left after the step."""
    for c in range(len(boost)):
        target = held + (1 - held) * min(max(pedal[c], 0.0), 1.0)
        behind = boost[c] - target
        if behind < 0:
            mean = -behind * (1 - quick[0]) * quick[1] / dt
            cond[c, POWER] *= 1 - worth * mean
            boost[c] = target + behind * quick[0]
        else:
            boost[c] = target + behind * slow


class Turbo(Effect):
    def __init__(self, params: TurboParams = TurboParams()):
        self.params = params

    def bind(self, sim) -> None:
        p = self.params
        self.boost = np.ones(sim.n_cars)       # 1 all there .. `held` after a long time off the throttle
        self._slow = float(np.exp(-sim.dt / p.slows_s))
        self._quick = (float(np.exp(-sim.dt / p.answers_s)), p.answers_s)
        self._worth = p.engine_share * (1 - p.without_boost)

    def renew(self, sim, c: int) -> None:
        self.boost[c] = 1.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        spool(self.boost, cond, actions[:, 1], sim.dt, self.params.held, self._slow, self._quick, self._worth)

    def channels(self) -> tuple[Channel, ...]:
        return (Channel("turbo_boost", "engine", "%", "boost there, of what full throttle needs", lambda p: 100 * self.boost),)
