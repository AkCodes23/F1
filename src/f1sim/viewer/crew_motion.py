"""What each of the 22 people of a pit crew does during a stop, second by second. No graphics here.

Everybody has a *stance*: numbers that name where the person is, how deep they kneel, where they look and where both
hands are (the columns below). It is given at a few moments of the stop's timetable (race/pit_crew.py) and glides between them.
Axes are the car's: x to its right, height, z forward, from the middle of the car. `out`: +1 when the garage is to its right.

[R] Mercedes: up to 22 people; three at every wheel. Where exactly they stand and how they move is [E].
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.pit_crew import Work

from .car_mesh import FRONT_AXLE, FRONT_WIDE_M, REAR_AXLE, REAR_WIDE_M, WHEEL_RADIUS_M

X, Z, HIP, FACE, LEAN, LEFT, RIGHT = 0, 1, 2, 3, 4, slice(5, 8), slice(8, 11)   # columns; FACE: rad from +z to +x
STAND, STOOP, KNEEL = 0.93, 0.72, 0.50      # m from the ground to the hips
LIFT_M, CAR_M, CAR_WIDE_M = 0.07, 5.6, 2.0
ASIDE_M, STEP_S = 0.75, 0.45                # room left for a car that comes or goes, and the time to close up


class Person(NamedTuple):
    role: str
    corner: int = -1   # of race/pit_crew.py's WHEELS
    side: int = 0      # +1 right


CREW = tuple(Person(role, k, (-1, 1)[k % 2]) for k in range(4) for role in ("gun", "wheel off", "wheel on")) + (
    Person("front jack", side=-1), Person("rear jack", side=1), Person("spare front jack", side=1), Person("spare rear jack", side=-1),
    Person("wing", side=-1), Person("wing", side=1), Person("steadies", side=-1), Person("steadies", side=1),
    Person("controller"), Person("extinguisher"))


def hubs() -> np.ndarray:
    """(4, 3) middles of the wheels on a car that stands on the ground."""
    front, rear = (CAR_WIDE_M - FRONT_WIDE_M) / 2, (CAR_WIDE_M - REAR_WIDE_M) / 2
    return np.array([(side * x, WHEEL_RADIUS_M, z * CAR_M) for x, z in ((front, FRONT_AXLE), (rear, REAR_AXLE)) for side in (-1, 1)])


_HUBS = hubs()


def ease(share):
    share = np.clip(share, 0.0, 1.0)
    return share * share * (3 - 2 * share)


def _glide(t: float, moments, places) -> np.ndarray:
    """Between places at given moments, which must rise."""
    k = int(np.clip(np.searchsorted(moments, t) - 1, 0, len(moments) - 2))
    share = ease((t - moments[k]) / max(moments[k + 1] - moments[k], 1e-6))
    return np.asarray(places[k]) + share * (np.asarray(places[k + 1]) - np.asarray(places[k]))


def car_lift(work: Work, t: float) -> float:
    """Metres that both jacks hold the car up."""
    return float(LIFT_M * ease((t - 0.4 * work.jacks_up) / (0.6 * work.jacks_up)) * (1 - ease((t - work.drop + 0.1) / 0.1)))


def wheels(work: Work, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(4, 3) middles of the old and of the new wheels."""
    old, new = np.zeros((4, 3)), np.zeros((4, 3))
    for k, (hub, wheel) in enumerate(zip(_HUBS, work.wheels)):
        side, on_car = np.sign(hub[0]), hub + (0, car_lift(work, t), 0)
        beside = hub + (side * 0.55, 0.08, 0)
        away, ready = hub + (side * 0.75, 0.0, -0.75), hub + (side * 0.80, 0.16, 1.05)
        halfway = wheel.nut_off + 0.5 * (wheel.old_off - wheel.nut_off)
        old[k] = _glide(t, (wheel.nut_off, halfway, wheel.old_off), (on_car, beside, away))
        comes = wheel.new_on - 0.55 * (wheel.new_on - wheel.old_off)
        new[k] = _glide(t, (wheel.old_off - 0.1, comes, wheel.new_on), (ready, beside, on_car))
    return old, new


def _stance(x, z, hip, face, lean, left, right) -> np.ndarray:
    return np.array([x, z, hip, face, lean, *left, *right], dtype=float)


def _towards(x, z, at) -> float:
    return float(np.arctan2(at[0] - x, at[2] - z))


def _at_ease(x, z, face) -> np.ndarray:
    """Standing with the arms down."""
    ahead, right = (np.sin(face), np.cos(face)), (np.cos(face), -np.sin(face))
    hand = lambda side: (x + 0.12 * ahead[0] + side * 0.30 * right[0], 0.86, z + 0.12 * ahead[1] + side * 0.30 * right[1])
    return _stance(x, z, STAND, face, 0.03, hand(-1), hand(1))


def stances(work: Work, t: float, out: int) -> np.ndarray:
    """(22, 11), `t` seconds after the car stood still. Before and after the stop everybody leaves room for the car."""
    old, new = wheels(work, t)
    rows = np.array([_ROLES[person.role](person, work, t, old, new, out) for person in CREW])
    aside = ASIDE_M * max(ease(-t / STEP_S), ease((t - work.green + STEP_S) / STEP_S))
    near = np.array([person.corner >= 0 or person.role in ("wing", "steadies") for person in CREW])
    shift = np.where(near, aside * np.sign(rows[:, X]), 0.0)
    rows[:, [X, 5, 8]] += shift[:, None]
    return rows


def walking_in(rows: np.ndarray, share: float, out: int) -> tuple[np.ndarray, np.ndarray]:
    """The crew on its way between the garage (0) and its places (1), and the metres that each person has walked."""
    door = np.array([_at_ease(out * (4.6 + 0.5 * (k % 3)), rows[k, Z] * 0.55, -out * np.pi / 2) for k in range(len(rows))])
    walked = np.hypot(*(rows[:, :2] - door[:, :2]).T) * ease(share)
    return door + ease(share) * (rows - door), walked


# ---------------------------------------------------------------- one function for each role


def _gun(person, work, t, old, new, out) -> np.ndarray:
    hub, wheel, side = _HUBS[person.corner], work.wheels[person.corner], person.side
    on, back = hub[0] + side * 0.50, hub[0] + side * 0.95
    grip = _glide(t, (0.0, 0.12, wheel.nut_off, wheel.nut_off + 0.12, wheel.new_on - 0.05, wheel.new_on + 0.05, wheel.tight, wheel.tight + 0.15),
                  (back, on, on, back, back, on, on, back))[()]
    x, high = hub[0] + side * 1.35, WHEEL_RADIUS_M + car_lift(work, t) + 0.25 * abs(grip - on)
    done = ease((t - wheel.tight - 0.1) / 0.25)                  # an arm goes up: this wheel is fixed
    left, right = np.array((grip, high, hub[2] - 0.05)), np.array((grip + side * 0.12, high - 0.04, hub[2] + 0.06))
    left = left + done * (np.array((x - side * 0.1, 1.75, hub[2] - 0.25)) - left)
    return _stance(x, hub[2], KNEEL, -side * np.pi / 2, 0.28 - 0.2 * done, left, right)


def _carrier(person, work, t, middle, behind: float) -> np.ndarray:
    """Holds the wheel at `middle` from the front (+1) or from behind (-1)."""
    side = person.side
    x, z = middle[0] + side * 0.12, middle[2] + behind * 0.62
    x = side * max(abs(x), 1.35)
    hold = lambda across, up: middle + np.array((across, up, behind * 0.26))
    face = np.pi if behind > 0 else 0.0
    inner, outer = hold(-side * 0.12, 0.05), hold(side * 0.16, 0.08)
    left_is_inner = (side > 0) == (behind < 0)
    left, right = (inner, outer) if left_is_inner else (outer, inner)
    return _stance(x, z, STOOP, face, 0.50, left, right)


def _off(person, work, t, old, new, out) -> np.ndarray:
    wheel = work.wheels[person.corner]
    holding = _carrier(person, work, t, old[person.corner], -1.0)
    away = _at_ease(holding[X], holding[Z] - 0.15, 0.0)
    return holding + ease((t - wheel.old_off - 0.1) / 0.5) * (away - holding)


def _on(person, work, t, old, new, out) -> np.ndarray:
    wheel = work.wheels[person.corner]
    holding = _carrier(person, work, t, new[person.corner], 1.0)
    away = _at_ease(holding[X] + person.side * 0.1, holding[Z] + 0.35, np.pi)
    return holding + ease((t - wheel.new_on - 0.1) / 0.5) * (away - holding)


def _jack(person, work, t, waiting, working, handle, gone) -> np.ndarray:
    """`handle`: where both hands press the lever down. It springs up again at the drop."""
    x, z = working
    face = _towards(x, z, (handle[0], 0, handle[1]))
    right = np.array((np.cos(face), 0.0, -np.sin(face))) * 0.13
    high = 1.02 - 0.30 * ease((t - 0.3 * work.jacks_up) / (0.7 * work.jacks_up)) * (1 - ease((t - work.drop + 0.1) / 0.1))
    grip = np.array((handle[0], high, handle[1]))
    busy = _stance(x, z, STAND - 0.06, face, 0.32, grip - right, grip + right)
    ready = _at_ease(*waiting, face)
    if t < work.drop:
        return _glide(t, (-0.35, 0.45 * work.jacks_up), (ready, busy))
    return _glide(t, (work.drop, max(work.total, work.drop + 0.3)), (busy, _at_ease(*gone, face)))


def _front_jack(person, work, t, old, new, out) -> np.ndarray:
    return _jack(person, work, t, (-1.45, 3.75), (-1.0, 3.75), (-0.62, 3.45), (-1.75, 3.85))


def _rear_jack(person, work, t, old, new, out) -> np.ndarray:
    return _jack(person, work, t, (1.45, -3.65), (0.55, -3.75), (0.25, -3.40), (1.45, -3.9))


def _spare(person, work, t, old, new, out) -> np.ndarray:
    front = person.role == "spare front jack"
    return _at_ease(person.side * 2.1, 4.3 if front else -4.4, np.pi if front else 0.0)


def _wing(person, work, t, old, new, out) -> np.ndarray:
    """Turns the flap, or takes part in changing the whole wing."""
    side, x, z = person.side, person.side * 1.42, 3.25
    flap = np.array((side * 0.95, 0.24, 2.80))
    busy = _stance(x, z, KNEEL, _towards(x, z, flap), 0.45, flap + (0, 0.05, 0.08), flap + (0, 0.02, -0.06))
    ready = _stance(x, z, KNEEL, _towards(x, z, flap), 0.15, (x - side * 0.2, 0.6, z - 0.3), (x - side * 0.1, 0.55, z - 0.35))
    until = work.drop - 0.1 if work.nose else 0.75 * work.drop
    return _glide(t, (0.0, 0.2, until, until + 0.25), (ready, busy, busy, ready))


def _steadies(person, work, t, old, new, out) -> np.ndarray:
    side, x, z = person.side, person.side * 1.30, -0.15
    body = np.array((side * 0.72, 0.80, z))
    busy = _stance(x, z, STAND - 0.08, -side * np.pi / 2, 0.38, body + (0, 0, -0.16 * side), body + (0, 0, 0.16 * side))
    ready = _at_ease(x, z, -side * np.pi / 2)
    return _glide(t, (0.0, 0.2, work.drop, work.drop + 0.2), (ready, busy, busy, ready))


def _controller(person, work, t, old, new, out) -> np.ndarray:
    """Beside the nose on the lane's side: looks back along the lane, one hand up until the car may go."""
    x, z = -out * 2.0, 4.6
    stance = _at_ease(x, z, np.pi)
    stop = 1 - ease((t - work.green) / 0.15)
    stance[RIGHT] = stance[RIGHT] + stop * (np.array((x - 0.22, 1.80, z - 0.22)) - stance[RIGHT])
    return stance


def _extinguisher(person, work, t, old, new, out) -> np.ndarray:
    stance = _at_ease(out * 2.7, -1.0, -out * np.pi / 2)
    stance[LEFT], stance[RIGHT] = (out * 2.4, 0.85, -1.12), (out * 2.4, 0.85, -0.88)
    return stance


_ROLES = {"gun": _gun, "wheel off": _off, "wheel on": _on, "front jack": _front_jack, "rear jack": _rear_jack, "spare front jack": _spare,
          "spare rear jack": _spare, "wing": _wing, "steadies": _steadies, "controller": _controller, "extinguisher": _extinguisher}
