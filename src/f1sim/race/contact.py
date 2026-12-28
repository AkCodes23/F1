"""Car-to-car contact: find overlapping cars, then push them apart and exchange momentum.

Cars are flat rectangles. Each touching pair gets one impulse at the middle of the overlap, with
restitution (bounce) and friction (scrape). Equal and opposite impulses keep momentum constant.
Restitution and friction are estimates: crash structures crush, so there is little bounce.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from .groups import check_race, group, wrapped_gap

RESTITUTION = 0.15      # estimate
FRICTION = 0.4          # estimate
SAME_ROAD_M = 50.0      # cars further apart along the lap are on another road (Suzuka's bridge)
PASSES = 4              # repeats, so that a push into a third car is also resolved
EDGE_TOLERANCE_M = 1e-6


class ContactResult(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray        # body frame, forward
    vy: np.ndarray        # body frame, left
    yaw_rate: np.ndarray
    severity: np.ndarray  # highest closing speed in m/s at which the car was hit, 0 without a hit
    touch: np.ndarray     # (cars, 4) of the hardest hit: see TOUCH


TOUCH = ("crush", "ahead", "left", "along")
# crush  m/s: this car alone against a rigid wall at that speed would have as much energy to crush. The energy that the
#        contact takes out of both cars [P] is shared equally [E]: 4 m/s nose to tail is 2 m/s against a wall for each
# ahead, left  m from the middle of the car to where it was hit
# along  0 .. 1: 1 when it was pushed along its own length, 0 when it was pushed sideways


def resolve_contacts(x: np.ndarray, y: np.ndarray, heading: np.ndarray, vx: np.ndarray, vy: np.ndarray,
                     yaw_rate: np.ndarray, mass: np.ndarray, yaw_inertia: np.ndarray, length: np.ndarray,
                     width: np.ndarray, race: np.ndarray, active: np.ndarray, s: np.ndarray | None = None,
                     lap_length: np.ndarray | None = None, dt: float = 0.05, restitution: float = RESTITUTION,
                     friction: float = FRICTION) -> ContactResult:
    """New state after contact. The inputs are not changed.

    Pass `s` and `lap_length` on circuits that cross themselves, or cars on the bridge hit those below.
    `dt` is the time since the last call; it tells a fast rear-end hit from a side hit.
    """
    if (s is None) != (lap_length is None):
        raise ValueError("give both s and lap_length, or neither")
    race = check_race(race)
    if s is None:
        s, lap_length = np.zeros(len(race)), np.ones(len(race))
    body = np.empty((len(race), 12))
    for i, column in enumerate((x, y, vx, vy, yaw_rate, heading)):
        body[:, i] = column
    body[:, 6], body[:, 7] = 1.0 / np.asarray(mass), 1.0 / np.asarray(yaw_inertia)
    body[:, 8], body[:, 9] = np.asarray(length) / 2, np.asarray(width) / 2
    body[:, 10], body[:, 11] = np.cos(body[:, 5]), np.sin(body[:, 5])
    lap_length = np.asarray(lap_length, dtype=np.float64)
    severity, touch = _resolve(body, race, np.asarray(active, dtype=np.bool_), np.asarray(s) % lap_length, lap_length,
                        dt, restitution, friction)
    return ContactResult(*(body[:, i].copy() for i in range(5)), severity, touch)


# Columns of `body`: 0 x, 1 y, 2 vx, 3 vy, 4 yaw rate, 5 heading, 6 1/mass, 7 1/inertia,
# 8 half length, 9 half width, 10 cos(heading), 11 sin(heading). A car's velocity is in the world frame from its first hit until
# the end of _resolve_race.

@njit(cache=True)
def _resolve(body, race, active, s, lap_length, dt, restitution, friction):
    severity, touch = np.zeros(len(race)), np.zeros((len(race), 4))
    cars, starts = group(race, active)
    biggest = 0
    for r in range(len(starts) - 1):
        biggest = max(biggest, starts[r + 1] - starts[r])
    pairs = np.empty((biggest * (biggest - 1) // 2 + 1, 2), dtype=np.int64)
    in_world = np.zeros(len(race), dtype=np.bool_)
    for r in range(len(starts) - 1):
        row = cars[starts[r]:starts[r + 1]]
        count = _close_pairs(body, row, s, lap_length, pairs)
        if count:
            _resolve_race(body, row, pairs[:count], in_world, severity, touch, dt, restitution, friction)
    return severity, touch


@njit(cache=True)
def _close_pairs(body, cars, s, lap_length, pairs):
    """Cheap filter: keep pairs whose surrounding circles (plus a metre) meet on the same road."""
    count = 0
    for m in range(len(cars)):
        a = cars[m]
        for k in range(m + 1, len(cars)):
            b = cars[k]
            dx, dy = body[b, 0] - body[a, 0], body[b, 1] - body[a, 1]
            reach = body[a, 8] + body[a, 9] + body[b, 8] + body[b, 9] + 1.0
            if dx * dx + dy * dy > reach * reach:
                continue
            if abs(wrapped_gap(s[a], s[b], lap_length[a])) > SAME_ROAD_M:
                continue
            pairs[count, 0], pairs[count, 1] = a, b
            count += 1
    return count


@njit(cache=True)
def _resolve_race(body, cars, pairs, in_world, severity, touch, dt, restitution, friction):
    for _ in range(PASSES):
        any_hit = False
        for k in range(len(pairs)):
            a, b = pairs[k, 0], pairs[k, 1]
            nx, ny, overlap = _overlap(body, a, b, in_world, dt)
            if overlap <= 0.0:
                continue
            any_hit = True
            for c in (a, b):
                if not in_world[c]:
                    body[c, 2], body[c, 3] = _to_world(body, c, body[c, 2], body[c, 3])
                    in_world[c] = True
            px, py = _contact_point(body, a, b)
            closing = _collide(body, a, b, nx, ny, px, py, restitution, friction)
            severity[a], severity[b] = max(severity[a], closing), max(severity[b], closing)
            _note(body, a, b, nx, ny, px, py, closing, restitution, touch)
            _separate(body, a, b, nx, ny, overlap)
        if not any_hit:
            break
    for c in cars:
        if in_world[c]:
            body[c, 2], body[c, 3] = _to_body(body, c, body[c, 2], body[c, 3])


@njit(cache=True)
def _to_world(body, c, u, v):
    return u * body[c, 10] - v * body[c, 11], u * body[c, 11] + v * body[c, 10]


@njit(cache=True)
def _to_body(body, c, u, v):
    return u * body[c, 10] + v * body[c, 11], v * body[c, 10] - u * body[c, 11]


@njit(cache=True)
def _world_velocity(body, c, in_world):
    if in_world[c]:
        return body[c, 2], body[c, 3]
    return _to_world(body, c, body[c, 2], body[c, 3])


@njit(cache=True)
def _overlap(body, a, b, in_world, dt):
    """Separating-axis test. Returns the push direction (from a to b) and the overlap, 0 if apart.

    Normally the direction with the least overlap is right. But a car closing at 50 m/s is already
    2.5 m deep after one step, more than a car width. So if the overlap can have started within this
    step, take the direction in which the cars met last.
    """
    dx, dy = body[b, 0] - body[a, 0], body[b, 1] - body[a, 1]
    ax, ay = _world_velocity(body, a, in_world)
    bx, by = _world_velocity(body, b, in_world)
    least, recent = np.inf, dt
    nx = ny = depth = 0.0
    for axis in range(4):
        c = a if axis < 2 else b
        ux, uy = (-body[c, 11], body[c, 10]) if axis % 2 else (body[c, 10], body[c, 11])
        gap = dx * ux + dy * uy
        if gap < 0:
            ux, uy, gap = -ux, -uy, -gap
        overlap = _half_extent(body, a, ux, uy) + _half_extent(body, b, ux, uy) - gap
        if overlap <= EDGE_TOLERANCE_M:
            return 0.0, 0.0, 0.0
        closing = (ax - bx) * ux + (ay - by) * uy
        since = overlap / closing if closing > 1e-9 else np.inf
        # While no axis qualifies as recent, `recent` stays at dt and the least overlap decides.
        if since < recent or (recent == dt and overlap < least):
            nx, ny, depth = ux, uy, overlap
        recent, least = min(recent, since), min(least, overlap)
    return nx, ny, depth


@njit(cache=True)
def _half_extent(body, c, ux, uy):
    cos, sin = body[c, 10], body[c, 11]
    return body[c, 8] * abs(cos * ux + sin * uy) + body[c, 9] * abs(cos * uy - sin * ux)


@njit(cache=True)
def _contact_point(body, a, b):
    """Average of the corners of each car that lie inside the other one."""
    sx = sy = 0.0
    count = 0
    for one, other in ((a, b), (b, a)):
        for i in (-1.0, 1.0):
            for j in (-1.0, 1.0):
                u, v = _to_world(body, one, i * body[one, 8], j * body[one, 9])
                px, py = body[one, 0] + u, body[one, 1] + v
                lon, lat = _to_body(body, other, px - body[other, 0], py - body[other, 1])
                if abs(lon) <= body[other, 8] + EDGE_TOLERANCE_M and abs(lat) <= body[other, 9] + EDGE_TOLERANCE_M:
                    sx, sy, count = sx + px, sy + py, count + 1
    if count == 0:  # crossed like a plus sign: no corner is inside
        return 0.5 * (body[a, 0] + body[b, 0]), 0.5 * (body[a, 1] + body[b, 1])
    return sx / count, sy / count


@njit(cache=True)
def _collide(body, a, b, nx, ny, px, py, restitution, friction):
    """Bounce along the normal, then friction along the surface. Returns the closing speed."""
    arm = (px - body[a, 0], py - body[a, 1], px - body[b, 0], py - body[b, 1])
    closing = _relative_speed(body, a, b, arm, nx, ny)
    if closing <= 0.0:
        return 0.0
    push = (1.0 + restitution) * closing / _softness(body, a, b, arm, nx, ny)
    _apply(body, a, b, arm, -push * nx, -push * ny)
    tx, ty = -ny, nx
    sliding = _relative_speed(body, a, b, arm, tx, ty)
    scrape = sliding / _softness(body, a, b, arm, tx, ty)  # would stop the sliding completely
    scrape = min(max(scrape, -friction * push), friction * push)
    _apply(body, a, b, arm, -scrape * tx, -scrape * ty)
    return closing


@njit(cache=True)
def _note(body, a, b, nx, ny, px, py, closing, restitution, touch):
    """Keeps the hardest hit of each car in `touch`."""
    arm = (px - body[a, 0], py - body[a, 1], px - body[b, 0], py - body[b, 1])
    taken = closing * closing * (1.0 - restitution * restitution) / _softness(body, a, b, arm, nx, ny) / 2.0  # J, both cars
    for c in (a, b):
        crush = np.sqrt(taken * body[c, 6])  # its half of the energy as its own kinetic energy
        if crush > touch[c, 0]:
            touch[c, 0] = crush
            touch[c, 1], touch[c, 2] = _to_body(body, c, px - body[c, 0], py - body[c, 1])
            touch[c, 3] = abs(nx * body[c, 10] + ny * body[c, 11])


@njit(cache=True)
def _relative_speed(body, a, b, arm, ux, uy):
    """Speed of car a relative to car b at the contact point, along (ux, uy)."""
    vx = (body[a, 2] - body[a, 4] * arm[1]) - (body[b, 2] - body[b, 4] * arm[3])
    vy = (body[a, 3] + body[a, 4] * arm[0]) - (body[b, 3] + body[b, 4] * arm[2])
    return vx * ux + vy * uy


@njit(cache=True)
def _softness(body, a, b, arm, ux, uy):
    """Change in relative speed at the contact point per unit of impulse."""
    turn_a, turn_b = arm[0] * uy - arm[1] * ux, arm[2] * uy - arm[3] * ux
    return body[a, 6] + body[b, 6] + turn_a * turn_a * body[a, 7] + turn_b * turn_b * body[b, 7]


@njit(cache=True)
def _apply(body, a, b, arm, jx, jy):
    """Impulse (jx, jy) on car a and its opposite on car b."""
    body[a, 2] += jx * body[a, 6]
    body[a, 3] += jy * body[a, 6]
    body[a, 4] += (arm[0] * jy - arm[1] * jx) * body[a, 7]
    body[b, 2] -= jx * body[b, 6]
    body[b, 3] -= jy * body[b, 6]
    body[b, 4] -= (arm[2] * jy - arm[3] * jx) * body[b, 7]


@njit(cache=True)
def _separate(body, a, b, nx, ny, overlap):
    """Move the cars apart, the lighter one further, so the common centre of mass stays put."""
    share = overlap / (body[a, 6] + body[b, 6])
    body[a, 0] -= nx * share * body[a, 6]
    body[a, 1] -= ny * share * body[a, 6]
    body[b, 0] += nx * share * body[b, 6]
    body[b, 1] += ny * share * body[b, 6]
