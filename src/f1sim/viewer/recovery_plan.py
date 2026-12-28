"""How a car that is out of the race leaves the road: when, from which side, and where lorry, crane and car are at each moment.

The race (race/race.py) stops counting such a car as an obstacle CLEARED_AFTER_S after it is out. This is only how that
looks: by then the car hangs above the others. Pure numpy, nothing here is read by the simulation.

Times, sizes and the way it is done are [E]: lorries with a crane behind the barrier are common, but no two circuits are alike.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from f1sim.race.race import CLEARED_AFTER_S

from .trackside import LEAP_M

LIFT_S = CLEARED_AFTER_S - 1.6                 # s after the car is out: it leaves the ground
ARRIVE_S, REACH_S = 3.0, 2.0                   # before that: driving up, and swinging the hook over the car
UP_S, OVER_S, DOWN_S, STOW_S, LEAVE_S = 3.6, 6.0, 3.6, 2.6, 12.0   # after it
GONE_S = LIFT_S + UP_S + OVER_S + DOWN_S + STOW_S + LEAVE_S
STILL_MPS = 0.5                                # a car that rolls is not lifted yet
LATE_S = LIFT_S - ARRIVE_S - REACH_S           # later than this after it was out, a car that stops moves everything back

LORRY_M = (10.4, 2.5)                          # long and wide
PIVOT_M, BED_M = (2.35, 3.3), (-1.75, 1.22)    # (ahead of its middle, up): foot of the boom, and the bed under the car
STOWED_M = (5.4, 4.7)                          # the hook when nothing hangs on it: behind the pivot, up
HOOK_M = 2.5                                   # from the wheels of the car up to the hook
TIP_M = 2.2                                    # least from the hook up to the tip of the boom
CARRY_M = 5.4                                  # wheels above the ground while it swings over a fence of 4 m
BEHIND_M = 3.3                                 # from the barrier's face to the middle of a lorry behind it
NEAR_M = 8.0                                   # in a wide run-off it drives up to the car, this far beyond it
WIDE_M = 14.0                                  # a barrier further than this beyond the car: run-off that wide
ROAD_ROOM_M = 2.3                              # least from the middle of the lorry to any road
LEAST_OFF_M = 6.0                              # and from the edge of the road where the car lies, in a wide run-off
APART_M = 14.0                                 # between two lorries at work
COMES_M, GOES_M = 45.0, 130.0
STEEP = 0.2                                    # it never leans more than this, whatever the ground does
LOW_M = 1.5                                    # what is lower than this does not stand in its way
MAST_SPARE_M = 2.0                             # the pivot above a building in which the crane has to stand


class Way(NamedTuple):
    """The way of one lorry. `along`: metres from where it stops, rising. `points` (N, 2), `ground` (N,)."""
    along: np.ndarray
    points: np.ndarray
    ground: np.ndarray
    pivot: float        # height of the boom's foot above the ground

    def at(self, along: float) -> np.ndarray:
        """x, y, height, heading, climb there."""
        find = lambda d: np.array([np.interp(d, self.along, a) for a in (*self.points.T, self.ground)])
        middle, back, front = find(along), find(along - 4.0), find(along + 4.0)
        ahead = front - back
        flat = max(float(np.hypot(*ahead[:2])), 1e-6)
        return np.array([*middle, np.arctan2(ahead[1], ahead[0]), np.clip(ahead[2] / flat, -STEEP, STEEP)])


class Scene(NamedTuple):
    """One moment. `lorry` and `car`: x, y, height, heading, climb (and lean); `pivot`, `tip`, `hook`: x, up, y."""
    lorry: np.ndarray
    car: np.ndarray
    pivot: np.ndarray
    tip: np.ndarray
    hook: np.ndarray
    holds: bool


class Roadside:
    """Where lorries can stand and drive on one circuit.

    `away` (n, 2): metres from the road's edge to the barrier, left and right. `ground`: height at points. `top`: how high
    things stand at points, -inf where there is nothing. `pits`: whether points lie in the pit area.
    """

    def __init__(self, track, away: np.ndarray, ground, top=None, pits=None):
        self.track, self.away, self.ground = track, np.asarray(away, float), ground
        self._top, self._pits = top, pits
        self._tree, self._half = cKDTree(track.centre), np.maximum(track.w_left, track.w_right)

    def way_to(self, s: float, lateral: float, others=()) -> Way:
        """For a car at `s`, `lateral` m left of the middle of the road; away from the lorries that stop at `others`."""
        best, least = None, np.inf
        for side in (0, 1):
            for shift in (0.0, APART_M, -APART_M, 2 * APART_M, -2 * APART_M):
                way, cost = self._try(s, lateral, side, shift, others)
                if cost < least:
                    best, least = way, cost
        return best

    def _try(self, s: float, lateral: float, side: int, shift: float, others) -> tuple[Way, float]:
        track, n = self.track, len(self.track.s)
        step = track.length / n
        stop = int(round((s + shift) / step)) % n
        k = (stop + np.arange(-int(COMES_M / step), int(GOES_M / step) + 1)) % n
        edge, out, half = ((track.left, track.normal, track.w_left), (track.right, -track.normal, track.w_right))[side]
        beyond = (lateral if side == 0 else -lateral) - float(half[stop])     # of the car, + off the road
        away = self.away[k, side]
        first = int(COMES_M / step)
        if away[first] - beyond > WIDE_M:
            off = np.full(len(k), max(beyond + NEAR_M, LEAST_OFF_M))
            crosses = off > away - 2.0
        else:
            off = away + BEHIND_M
            crosses = np.zeros(len(k), dtype=bool)
        crosses |= np.abs(np.diff(away, prepend=away[0])) > LEAP_M
        points = edge[k] + out[k] * off[:, None]
        points = np.column_stack([_softly(p) for p in points.T])
        ground = np.asarray(self.ground(points), float)
        high = np.zeros(len(k)) if self._top is None else np.maximum(np.asarray(self._top(points)) - ground, 0.0)
        distance, i = self._tree.query(points)
        on_road = distance - self._half[i] < ROAD_ROOM_M
        in_pits = np.zeros(len(k), dtype=bool) if self._pits is None else np.asarray(self._pits(points), dtype=bool)
        shut = crosses | on_road | in_pits | (high > LOW_M)
        a, b = _open_part(shut, first)
        along = np.append(0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T)))
        along -= along[first]
        car = np.array(track.pose_at(s % track.length, lateral)[:2])
        reach = float(np.hypot(*(points[first] - car)))
        crowded = any(np.hypot(*(points[first] - other)) < APART_M * 0.8 for other in others)
        cost = (reach + 1000.0 * on_road[first] + 500.0 * in_pits[first] + 100.0 * (high[first] > LOW_M) + 200.0 * crowded
                + 0.1 * (along[-1] - along[b]) + 0.2 * (along[a] - along[0]) + 0.3 * abs(shift))
        pivot = max(PIVOT_M[1], high[first] + MAST_SPARE_M) if high[first] > LOW_M else PIVOT_M[1]
        return Way(along[a:b + 1], points[a:b + 1], ground[a:b + 1], pivot), cost


def _softly(values: np.ndarray, half: int = 3) -> np.ndarray:
    """Averaged over a few stations, the ends kept."""
    padded = np.concatenate([2 * values[0] - values[half:0:-1], values, 2 * values[-1] - values[-2:-half - 2:-1]])
    return np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")


def _open_part(shut: np.ndarray, at: int) -> tuple[int, int]:
    """First and last index around `at` that can be reached from it; at least its neighbours."""
    before, after = np.flatnonzero(shut[:at]), np.flatnonzero(shut[at + 1:])
    a = int(before[-1]) + 1 if len(before) else 0
    b = at + int(after[0]) if len(after) else len(shut) - 1
    return max(min(a, at - 1), 0), min(max(b, at + 1), len(shut) - 1)


def moment(t: float, car: np.ndarray, way: Way) -> Scene | None:
    """`t`: s since the car was out (less what it was late, see LATE_S). `car`: x, y, height, heading, climb, lean where it stopped.
    None before the lorry comes and after it has gone."""
    begun = LIFT_S - REACH_S - ARRIVE_S
    if not begun <= t < GONE_S:
        return None
    ease = lambda start, long: _smooth((t - start) / long)
    up, over = ease(LIFT_S, UP_S), ease(LIFT_S + 0.75 * UP_S, OVER_S)
    down = ease(LIFT_S + UP_S + OVER_S - 0.6, DOWN_S)
    set_down = LIFT_S + UP_S + OVER_S + DOWN_S
    stowed = ease(set_down + 0.2, STOW_S - 0.2)
    drive = np.clip((t - set_down - STOW_S) / LEAVE_S, 0.0, 1.0)
    comes = np.clip((t - begun) / ARRIVE_S, 0.0, 1.0)
    place = way.along[0] * (1 - comes) ** 2 + way.along[-1] * drive ** 2     # it brakes to a stop, and pulls away
    lorry = way.at(place)
    ahead = np.array([np.cos(lorry[3]), 0.0, np.sin(lorry[3])])
    pivot = np.array([lorry[0], lorry[2], lorry[1]]) + PIVOT_M[0] * ahead + (0, way.pivot + PIVOT_M[0] * lorry[4], 0)
    bed = np.array([lorry[0], lorry[2], lorry[1]]) + BED_M[0] * ahead + (0, BED_M[1] + BED_M[0] * lorry[4], 0)
    start = np.array([car[0], car[2], car[1]])
    high = max(start[1], lorry[2], pivot[1] - PIVOT_M[1]) + CARRY_M
    # the car: round the pivot, not straight through the crane
    wheels = _round(pivot, start, bed, over)
    wheels[1] = start[1] + (high - start[1]) * up + (bed[1] - high) * down
    parked = way.at(0.0)[3]
    turn = (parked - car[3] + np.pi / 2) % np.pi - np.pi / 2               # the shorter way, so it may lie back to front
    lying = 1.0 if np.cos(turn + car[3] - parked) > 0 else -1.0
    pose = np.array([wheels[0], wheels[2], wheels[1], car[3] + (turn + lorry[3] - parked) * over,
                     car[4] * (1 - up) + lying * lorry[4] * down, car[5] * (1 - up)])
    # the hook: from its rest to the car, with it, and back
    rest = pivot - STOWED_M[0] * ahead
    rest[1] = lorry[2] + STOWED_M[1] + way.pivot - PIVOT_M[1]
    above = wheels + (0, HOOK_M, 0)
    if t < LIFT_S:
        out = ease(LIFT_S - REACH_S, REACH_S - 0.3)
        hook = _round(pivot, rest, above, out)
        hook[1] = rest[1] + (above[1] - rest[1]) * out + 3.0 * np.sin(np.pi * out)
    else:
        hook = above + stowed * (rest - above)
    level = high + HOOK_M + TIP_M
    raised = ease(LIFT_S - REACH_S, REACH_S * 0.6) * (1 - stowed)
    tip = np.array([hook[0], rest[1] + 0.5 + (level - rest[1] - 0.5) * raised, hook[2]])
    return Scene(lorry, pose, pivot, tip, hook, LIFT_S - 0.3 <= t < set_down + 0.2)


def late(still_after: float) -> float:
    """How much later than usual everything happens for a car that stands `still_after` s after it is out."""
    return max(still_after - LATE_S, 0.0)


def _round(pivot, a, b, share: float) -> np.ndarray:
    """From a to b on an arc about the pivot, the shorter way; the height is that of `a`."""
    (ra, wa), (rb, wb) = ((np.hypot(p[0] - pivot[0], p[2] - pivot[2]), np.arctan2(p[2] - pivot[2], p[0] - pivot[0])) for p in (a, b))
    way = wa + ((wb - wa + np.pi) % (2 * np.pi) - np.pi) * share
    r = ra + (rb - ra) * share
    return np.array([pivot[0] + r * np.cos(way), a[1], pivot[2] + r * np.sin(way)])


def _smooth(share: float) -> float:
    share = float(np.clip(share, 0.0, 1.0))
    return share * share * (3 - 2 * share)
