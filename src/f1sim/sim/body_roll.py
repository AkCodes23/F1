"""Four corners on springs: the roll of the body, for Wheels(WheelParams(body_roll=True)).

Ride moves the body up, down and in pitch on two axles and lifts an axle by the mean of its two kerbs. Wheels gave a kerb
under one side to that wheel as a blow that was forgotten after 0.1 s. Here the difference between left and right gets
its own motion, so the two together are a car on four corners: with equal springs left and right, heave and pitch need only the
mean of an axle and roll only the difference [P], and each can be solved by itself.

    inertia x roll'' = mass x height x sideways acceleration - stiffness x roll - damping x roll' + what the kerbs push

Springs and anti-roll bars together resist roll with `roll_stiffness`, split front to rear as the set-up asks; the heave
element of each axle is in RideParams.stiff_front and stiff_rear, which are separate from it. So a kerb under both left wheels
lifts the left side, and one under the front left alone loads that wheel and the rear right one for as long as it is there.

Not joined: the leaning car's floor (Ride leaks by the steady lean), a wheel that hops, and bumps that differ left and right.
[P] physics, [E] estimate.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.linalg import expm

SUBSTEPS = 10   # numerical choice, as in ride.py


class Roll(NamedTuple):
    """Numbers for the compiled function."""
    motion: np.ndarray     # exact change of (rad, rad/s) over a substep for a body on its springs
    stiffness: float       # N m/rad, both axles together
    damping: float         # N m s/rad
    climb: float           # m travelled while a wheel climbs or drops most of a kerb
    h: float               # s, one substep


def roll_numbers(stiffness: float, inertia: float, damping_ratio: float, climb: float, dt: float) -> Roll:
    damping, h = 2 * damping_ratio * np.sqrt(stiffness * inertia), dt / SUBSTEPS
    rates = np.array([[0.0, 1.0], [-stiffness / inertia, -damping / inertia]])
    return Roll(np.ascontiguousarray(expm(rates * h)), stiffness, damping, climb, h)


@njit(cache=True)
def roll_body(c, lean, edge, moved, rise, roll_front, side_moment, speed, track_width, r):
    """One control step of car c. `lean`: rad and rad/s, + to the right. `edge`: slope of the road (rad, + left side higher)
    that the wheels of each axle have reached so far. Fills `moved`: N that each axle's right wheel carries more than
    half, and the left one less, as a mean over the step."""
    keep = np.exp(-speed * r.h / r.climb)
    angle, pace = lean[c, 0], lean[c, 1]
    moved[c, 0] = moved[c, 1] = 0.0
    for _ in range(SUBSTEPS):
        pushed = side_moment
        for i in range(2):
            share = roll_front if i == 0 else 1 - roll_front
            below = (rise[c, 2 * i] - rise[c, 2 * i + 1]) / track_width
            old = edge[c, i]
            edge[c, i] = below + (old - below) * keep
            turning = (edge[c, i] - old) / r.h
            force = share * (r.stiffness * (edge[c, i] + old) / 2 + r.damping * turning)
            pushed += force
            moved[c, i] -= force
        rest = pushed / r.stiffness
        before, was = angle, pace
        angle = rest + r.motion[0, 0] * (before - rest) + r.motion[0, 1] * was
        pace = r.motion[1, 0] * (before - rest) + r.motion[1, 1] * was
        held = r.stiffness * (before + angle) / 2 + r.damping * (was + pace) / 2
        moved[c, 0] += roll_front * held
        moved[c, 1] += (1 - roll_front) * held
    lean[c, 0], lean[c, 1] = angle, pace
    for i in range(2):
        moved[c, i] /= SUBSTEPS * track_width
