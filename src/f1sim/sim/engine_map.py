"""Power of the combustion engine over its speed, from the fuel-flow rule: BatchSim(..., effects=[EngineMap(), PowerUnit(), ...]).

The compiled step lets the whole power unit rise in proportion to rpm up to 10,500 and stay flat above it. Here:
  * fuel: at most 100 kg/h, and below 10,500 rpm at most 0.009 x rpm + 5.5 kg/h [R][1]. So an engine that turns slower
    burns less, gives less and feeds its turbine less;
  * friction grows with rpm squared [P], so with the fuel capped the power falls slowly above 10,500 rpm. That is why real
    drivers change up at 10,600 to 11,800 rpm [M] though 15,000 are allowed;
  * the electric motor does not follow the engine's rpm: the rule caps its power, not its torque at these speeds [P].
Only the engine changes, so a car whose rpm stay where the power was measured keeps that power (`REFERENCE_RPM`).

First gear is left alone: the clutch slips there and the tyres set the limit.
[R] published, [M] measured, [P] physics, [E] estimate.
[1] FIA Formula 1 Technical Regulations 5.1.4 and 5.1.5, quoted in f1technical.net/forum/viewtopic.php?p=915668. The 2026
    rules keep the same line times 30 MJ/kg (0.27 x rpm + 165 MJ/h, fia_2026_..._pu_-_issue_6 article 5.4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .dynamics import COND, FULL_POWER_RPM, IDLE_RPM
from .effects import Effect
from .telemetry import Channel

POWER = COND["power"]
FLOW_PER_RPM, FLOW_AT_ZERO = 0.009, 5.5   # kg/h [R][1]
MOST_FLOW = 100.0                          # kg/h [R][1]
REFERENCE_RPM = 11100.0                    # median of the real full-throttle samples on straights [M]
ENGINE_SHARE = 0.85                        # of the power at the wheels, for cars without a battery model; as TurboParams [E]


def fuel_limit(rpm) -> np.ndarray:
    """kg/h that the rules allow."""
    return np.minimum(FLOW_PER_RPM * np.asarray(rpm, dtype=float) + FLOW_AT_ZERO, MOST_FLOW)


@dataclass(frozen=True)
class EngineMapParams:
    friction_share: float = 0.126   # friction at FRICTION_AT over the power at REFERENCE_RPM: 75 of 596 kW, as Drivetrain [E]
    friction_at: float = 11000.0

    def __post_init__(self):
        if not 0 <= self.friction_share < 1:
            raise ValueError("friction_share must be at least 0 and below 1")
        if not 5000 < self.friction_at < 15000:
            raise ValueError("friction_at must be between 5000 and 15000 rpm")


@njit(cache=True)
def fuel_and_power(flow, share, shape, v, gear, ratios, friction_share, friction_at):
    """Fills, per car: fuel flow over the full one, engine power over that at REFERENCE_RPM, and what the compiled step
    is about to multiply the power by."""
    rest = 1 + friction_share * (REFERENCE_RPM / friction_at) ** 2
    for c in range(len(v)):
        rpm = max(60 * abs(v[c]) / ratios[gear[c] - 1], IDLE_RPM)
        shape[c] = min(rpm / FULL_POWER_RPM, 1.0) if gear[c] > 1 else 1.0
        if gear[c] == 1:
            rpm = max(rpm, REFERENCE_RPM)
        flow[c] = min((FLOW_PER_RPM * rpm + FLOW_AT_ZERO) / MOST_FLOW, 1.0)
        share[c] = max(rest * flow[c] - friction_share * (rpm / friction_at) ** 2, 0.0)


class EngineMap(Effect):
    """Give it before PowerUnit, which takes the motor's part out of what is possible."""

    def __init__(self, params: EngineMapParams = EngineMapParams()):
        self.params = params

    def bind(self, sim) -> None:
        self.flow, self.power, self._shape = np.ones((3, sim.n_cars))

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p = self.params
        fuel_and_power(self.flow, self.power, self._shape, sim.v, sim.gear, sim._gears, p.friction_share, p.friction_at)
        if sim.wearing:
            sim.wearing.limit_engine(cond, self.power, self.flow)
        else:
            cond[:, POWER] *= ENGINE_SHARE * self.power + 1 - ENGINE_SHARE
        cond[:, POWER] /= self._shape

    def share(self, rpm) -> np.ndarray:
        """Power of the engine at full throttle over that at REFERENCE_RPM."""
        p = self.params
        lost = lambda n: p.friction_share * np.square(np.asarray(n, dtype=float) / p.friction_at)
        return (1 + lost(REFERENCE_RPM)) * fuel_limit(rpm) / MOST_FLOW - lost(rpm)

    def channels(self) -> tuple[Channel, ...]:
        return (Channel("fuel_limit", "fuel", "kg/h", "most fuel that the rules allow at this engine speed",
                        lambda p: MOST_FLOW * self.flow),
                Channel("engine_share", "engine", "%", "power of the engine at full throttle over that at 11,100 rpm",
                        lambda p: 100 * self.power))
