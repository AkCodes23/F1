"""Engine braking, gear-change time, lock-up and wheelspin: BatchSim(..., effects=[..., Drivetrain()]).

Engine braking: off the throttle the engine is turned by the rear wheels. It shows below COAST_PEDAL of throttle.
Under braking, brake-by-wire counts it into what the rear axle was asked for: the car slows no harder, and the discs
and the motor have that much less to do.
Gear changes: no power for `shift_s` after each upward change. A seamless gearbox takes about 3 ms [R][1], so a whole
lap of changes costs hundredths of a second; the field exists to study worse gearboxes, not to find lap time.
Sliding wheels (`slide_loss`, off by default): asking an axle for far more than it can give costs part of the force.
It is off because the rule drivers, the trained ones and a keyboard all brake with a full pedal, which no human does at
every speed: they would lock at every corner. Switch it on for a driver who can modulate the pedal.

[R] published, [E] estimate. [1] jalopnik.com "How F1 Transmissions Can Select Two Gears At Once" (2 ms); others say 3.
The real laps on disk cannot check any of this: at 4 samples a second they hold about 30 moments of free coasting, most
of them in corners, which read 0.5 to 3 m/s^2 more than air and rolling resistance.
Left out: a differential and the wheels' own speed. Nothing published would say whether they were right.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import COAST_PEDAL, COND
from .effects import Effect
from .telemetry import Channel

FRICTION_AT = 11000.0    # rpm at which `friction_power` holds
COAST, SLIDE, POWER = COND["coast_w"], COND["slide_loss"], COND["power"]


@dataclass(frozen=True)
class DrivetrainParams:
    friction_power: float = 75e3   # W the closed engine takes at FRICTION_AT, grows with rpm squared [E]
    shift_s: float = 0.003         # s without power per upward gear change [R][1]
    slide_loss: float = 0.0        # share of the force lost by locked or spinning wheels; 0.1-0.2 is believable [E]

    def __post_init__(self):
        for name, high in (("friction_power", 3e5), ("shift_s", 0.5), ("slide_loss", 0.5)):
            if not 0 <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between 0 and {high}, got {getattr(self, name)}")


class Drivetrain(Effect):
    def __init__(self, params: DrivetrainParams = DrivetrainParams()):
        self.params = params

    def bind(self, sim) -> None:
        self._gear = sim.gear.copy()
        self._cut = np.zeros(sim.n_cars)       # s of power still to be lost
        self._coast = np.zeros(sim.n_cars)     # W

    def renew(self, sim, c: int) -> None:
        self._gear[c], self._cut[c] = sim.gear[c], 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p = self.params
        self._coast = p.friction_power * np.square(sim.rpm / FRICTION_AT)
        cond[:, COAST] += self._coast
        cond[:, SLIDE] += p.slide_loss
        lost = np.minimum(self._cut, sim.dt)
        cond[:, POWER] *= 1 - lost / sim.dt
        self._cut = self._cut - lost

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        self._cut = self._cut + self.params.shift_s * np.maximum(sim.gear - self._gear, 0)
        self._gear = sim.gear.copy()

    def channels(self) -> tuple[Channel, ...]:
        return (
            Channel("engine_braking", "engine", "kW", "power the closed engine takes from the rear wheels",
                    lambda step: self._taken(step.sim) / 1e3),
        )

    def _taken(self, sim) -> np.ndarray:
        """W, as sim/dynamics.py applies it: fading with the throttle and towards standstill."""
        return self._coast * np.clip(1 - sim.last_pedal / COAST_PEDAL, 0, 1) * np.minimum(sim.v**2 / 100, 1)
