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

from .session import KeyboardControl, asked_by

LEVELS = STANDARD, EXPERT, RAW = ("standard", "expert", "raw")
SAYS = {STANDARD: "Driving help: standard, within the grip of the tyres", EXPERT: "Driving help: expert, gentle keys without a limit",
        RAW: "Driving help: off"}
FADE_S, BRAKES_FADE_S = 0.5, 0.15    # in which a car goes over from its driver to the person, and its brakes, which cannot wait

PRESS_PER_S, RELEASE_PER_S = 8.0, 14.0     # how fast a key moves a pedal
WINDS_PER_S = 7.0            # how fast the wheel follows the keys, as a heavy wheel on a spring: it starts slowly, winds on and arrives softly,
                             # so a tap stays small and a held key bends the way of the car bit by bit
SENSITIVITY = (0.55, 0.75, 1.0, 1.35, 1.8)      # how many times as fast the wheel follows the keys, from the calmest setting to the sharpest
USUAL = 3                    # of those settings, counted from 1
SLIP_ROOM = 0.03             # rad of lock beyond what steady cornering at the limit needs; dynamics.py allows STEER_BEYOND_GRIP
SURE = 0.92                  # share of the judged grip that is used
SLIDES_FROM, CATCHES = 0.05, 1.2           # rad between where the car points and goes, and rad of lock against each rad beyond
SPINS_FROM, SLOWS_TURN = 1.05, 0.25        # turning faster than so many times the tightest bend; lock per rad/s beyond
THROTTLE_LEFT, BRAKES_LEFT = 0.04, 0.12    # least that is left of a pedal in a bend
TURN_BRAKING = 1.05          # share of the tightest bend that the wheel asks for under full brakes: braked front tyres turn the car less
BEND_LEAVES = 0.5            # share of what the tyres can brake that a bend leaves at least
TURN_FIRST = 0.8             # share of the grip that a steering key at full takes from the pedals


def after(level: str) -> str:
    return LEVELS[(LEVELS.index(level) + 1) % len(LEVELS)]


def sensitivity_from(saved) -> int:
    """The setting that was `saved`, or the usual one if that is none."""
    return saved if type(saved) is int and 1 <= saved <= len(SENSITIVITY) else USUAL


class Hands(KeyboardControl):
    """One person's hands and feet at the wheel of one car."""

    def __init__(self, steer: float = 0.0, pedal: float = 0.0):
        super().__init__(steer)
        self.pedal = float(pedal)
        self._winding = 0.0               # per s, how fast the wheel turns by the keys

    def drive(self, keys, axes, sim, c: int, felt: float, level: str, sensitivity: int = USUAL) -> tuple[float, float]:
        """(steering, + to the left; pedal, + throttle) for car `c`. `felt`: share of the usual grip that its driver counts on.
        `sensitivity`: how fast keys turn the wheel, 1 to 5; it changes neither how far they turn it nor a gamepad."""
        if level not in LEVELS:
            raise ValueError(f"no driving help {level!r}; there are {', '.join(LEVELS)}")
        if axes is not None:
            steer, pedal = (float(a) for a in np.clip(axes, -1, 1))
            self.steer, self._winding = steer, 0.0      # the keys go on from here
        else:
            steer, pedal = self._keys(keys, sim.dt, level, SENSITIVITY[sensitivity - 1])
        self.pedal = pedal
        return self._within_grip(steer, pedal, sim, c, felt) if level == STANDARD and sim.car.dynamic else (steer, pedal)

    def _keys(self, keys, dt: float, level: str, speed: float) -> tuple[float, float]:
        if level == RAW:
            return self.update(keys, dt * speed)
        want, wanted = asked_by(keys)
        winds = WINDS_PER_S * speed
        behind, fades = self.steer - want, np.exp(-winds * dt)       # a critically damped spring, solved for one step
        push = self._winding + winds * behind
        self.steer = float(np.clip(want + (behind + push * dt) * fades, -1, 1))
        self._winding = float((self._winding - winds * push * dt) * fades)
        from_zero = self.pedal if self.pedal * wanted > 0 else 0.0     # the foot changes pedals at once
        rate = (PRESS_PER_S if abs(wanted) > abs(from_zero) else RELEASE_PER_S) * dt
        return self.steer, from_zero + float(np.clip(wanted - from_zero, -rate, rate))

    @staticmethod
    def _within_grip(steer: float, pedal: float, sim, c: int, felt: float) -> tuple[float, float]:
        car, v = sim.car, max(float(sim.v[c]), 1.0)
        felt = min(felt, float(sim.surface[c]))      # grass and kerbs hold less than what the drivers count on for the road
        grip = float(car.grip(v)) * SURE * min(felt, 1.0)
        lock = min(car.max_steer, car.wheelbase * float(car.grip(v)) / v**2 + STEER_BEYOND_GRIP)    # rad at full input
        bend = car.wheelbase * grip / v**2                                          # rad for the tightest steady bend
        turning_share = 1 - (1 - TURN_BRAKING) * min(max(-pedal, 0.0), 1.0)
        most = min((bend + SLIP_ROOM) * turning_share / lock, 1.0)
        angle = steer * most * lock
        slide = float(np.arctan2(sim.vy[c], v))
        against = CATCHES * np.sign(slide) * max(abs(slide) - SLIDES_FROM, 0.0)
        turning = float(sim.yaw_rate[c])
        against -= SLOWS_TURN * np.sign(turning) * max(abs(turning) - SPINS_FROM * grip / v, 0.0)
        asked = min(abs(angle) / max(bend * turning_share, 1e-6), 1.0)
        used = min(max(abs(float(sim.force[c, FORCE["ay"]])) / grip, TURN_FIRST * asked * turning_share), 1.0)
        steady = max(1 - 6 * max(abs(slide) - SLIDES_FROM, 0.0), 0.0)       # nothing for the pedals in a slide
        left = np.sqrt(1 - used**2) * steady
        if pedal > 0:
            pedal = min(pedal, max(float(car.traction_pedal(v, SURE * min(felt, 1.0))) * left, THROTTLE_LEFT))
        elif pedal < 0:
            left = max(left, BEND_LEAVES * steady)
            full = car.mass * float(car.slowing_down(v, SURE * min(felt, 1.0))) / car.brake_force   # that uses the tyres up
            pedal = max(pedal, -min(max(full * left, BRAKES_LEFT), 1.0))
        return float(np.clip((angle + against) / lock, -1, 1)), float(pedal)
