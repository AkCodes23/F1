"""Turns what a person asks with keys or a gamepad into steering and pedal, with as much help as they want.

A key is all or nothing: held, it asks for full throttle, full brakes or full lock, which no tyre holds for long. The help
only takes from what was asked, or steers against a slide; the car, its grip and the other drivers know nothing of it.

  standard  pedals and steering stay within what the tyres hold, and small slides are caught
  expert    keys press the pedals and turn the wheel more gently, without a limit
  raw       every key at once and in full
No graphics library here. Every number is [E], tuned with a program that drives with keys alone (tests/test_driving_help.py).
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.dynamics import FORCE, STEER_BEYOND_GRIP

from .session import KeyboardControl

LEVELS = STANDARD, EXPERT, RAW = ("standard", "expert", "raw")
SAYS = {STANDARD: "Driving help: standard, within the grip of the tyres", EXPERT: "Driving help: expert, gentle keys without a limit",
        RAW: "Driving help: off"}
FADE_S = 0.5                 # in which a car goes over from its driver to the person

PRESS_PER_S, RELEASE_PER_S = 8.0, 14.0     # how fast a key moves a pedal
FAST_MPS, FAST_WINDS = 80.0, 0.5           # at this speed a key winds the wheel on at this share of the usual rate
SLIP_ROOM = 0.03             # rad of lock beyond what steady cornering at the limit needs; dynamics.py allows STEER_BEYOND_GRIP
SURE = 0.92                  # share of the judged grip that is used
SLIDES_FROM, CATCHES = 0.05, 1.2           # rad between where the car points and goes, and rad of lock against each rad beyond
SPINS_FROM, SLOWS_TURN = 1.05, 0.25        # turning faster than so many times the tightest bend; lock per rad/s beyond
THROTTLE_LEFT, BRAKES_LEFT = 0.04, 0.12    # least that is left of a pedal in a bend


def after(level: str) -> str:
    return LEVELS[(LEVELS.index(level) + 1) % len(LEVELS)]


class Hands(KeyboardControl):
    """One person's hands and feet at the wheel of one car."""

    def __init__(self, steer: float = 0.0, pedal: float = 0.0):
        super().__init__(steer)
        self.pedal = float(pedal)

    def drive(self, keys, axes, sim, c: int, felt: float, level: str) -> tuple[float, float]:
        """(steering, + to the left; pedal, + throttle) for car `c`. `felt`: share of the usual grip that its driver counts on."""
        if level not in LEVELS:
            raise ValueError(f"no driving help {level!r}; there are {', '.join(LEVELS)}")
        if axes is not None:
            steer, pedal = (float(a) for a in np.clip(axes, -1, 1))
            self.steer = steer            # the keys go on from here
        else:
            steer, pedal = self._keys(keys, sim.dt, level, float(sim.v[c]))
        self.pedal = pedal
        return self._within_grip(steer, pedal, sim, c, felt) if level == STANDARD and sim.car.dynamic else (steer, pedal)

    def _keys(self, keys, dt: float, level: str, v: float) -> tuple[float, float]:
        if level == RAW:
            return self.update(keys, dt)
        before = self.steer
        steer, wanted = self.update(keys, dt)
        if abs(steer) > abs(before):       # winding on, not letting go
            self.steer = steer = before + (steer - before) * (1 - (1 - FAST_WINDS) * min(max(v, 0.0) / FAST_MPS, 1.0))
        from_zero = self.pedal if self.pedal * wanted > 0 else 0.0     # the foot changes pedals at once
        rate = (PRESS_PER_S if abs(wanted) > abs(from_zero) else RELEASE_PER_S) * dt
        return steer, from_zero + float(np.clip(wanted - from_zero, -rate, rate))

    @staticmethod
    def _within_grip(steer: float, pedal: float, sim, c: int, felt: float) -> tuple[float, float]:
        car, v = sim.car, max(float(sim.v[c]), 1.0)
        grip = float(car.grip(v)) * SURE * min(felt, 1.0)
        lock = min(car.max_steer, car.wheelbase * float(car.grip(v)) / v**2 + STEER_BEYOND_GRIP)    # rad at full input
        bend = car.wheelbase * grip / v**2                                          # rad for the tightest steady bend
        most = min((bend + SLIP_ROOM) / lock, 1.0)
        angle = steer * most * lock
        slide = float(np.arctan2(sim.vy[c], v))
        against = CATCHES * np.sign(slide) * max(abs(slide) - SLIDES_FROM, 0.0)
        turning = float(sim.yaw_rate[c])
        against -= SLOWS_TURN * np.sign(turning) * max(abs(turning) - SPINS_FROM * grip / v, 0.0)
        asked = min(abs(angle) / max(bend, 1e-6), 1.0)
        used = min(max(abs(float(sim.force[c, FORCE["ay"]])) / grip, 0.9 * asked), 1.0)
        left = np.sqrt(1 - used**2) * max(1 - 6 * max(abs(slide) - SLIDES_FROM, 0.0), 0.0)
        if pedal > 0:
            pedal = min(pedal, max(float(car.traction_pedal(v, SURE * min(felt, 1.0))) * left, THROTTLE_LEFT))
        elif pedal < 0:
            full = car.mass * float(car.slowing_down(v, SURE * min(felt, 1.0))) / car.brake_force   # that uses the tyres up
            pedal = max(pedal, -min(max(full * left, BRAKES_LEFT), 1.0))
        return float(np.clip((angle + against) / lock, -1, 1)), float(pedal)
