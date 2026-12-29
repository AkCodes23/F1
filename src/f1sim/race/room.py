"""Room for two: what a driver of the corrected car does on its path for a car alongside, and which path it can still reach.

The racing line uses all of the road (sim/limit_plan.py), so two cars side by side have to share it. `drivers` is a
RaceDrivers.
"""
from __future__ import annotations

import numpy as np

from .paths import LINE, STEP_M

OVERLAP_M = 7.0            # m along the road between the middles of two cars up to which one is alongside
REACH_SHARE = 0.85         # share of the grip that a change of path may ask for, the bend of the new path included [E]
PAST_M = 0.3               # m past the edge of what a driver uses that a change of path may lead [E]
SETTLES_S, BRAKES = 0.5, 20.0            # s on the racing line before a car brakes for a bend, and m/s^2 from which that counts as braking [E]
LIFTS = 8.0                # m/s^2 from which braking keeps a car off its line if its own path is nearly as good [E]
SIDE_PATH, SEES_S = 0.7, 4.0            # share of the line's speed that makes a path good enough, and s of road that a driver compares [E]
ALONGSIDE_M, SIDE_ROOM_M = 1.5, 2.7    # sideways from which a car is alongside, and what two cars leave between their middles [E]
BESIDE_S = np.array([0.0, 0.3, 0.6, 0.9])   # s ahead at which a driver checks that [E]


def beside(drivers, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """m to the left that each car moves over for one alongside, where their paths come too near each other shortly. The
    racing line uses all of the road, and in a braking zone or a bend it is too late for another path. `low`, `high`: how far beside its
    path each car may be. What one cannot give at the edge of the road, the other gives (Monza, first chicane)."""
    sim, race, path = drivers.race.sim, drivers.race, drivers.expert.path
    length, move = drivers.paths.length, np.zeros(drivers.race.sim.n_cars)
    on = np.flatnonzero(race.running & ~race.absent & ~sim.held)
    for i, c in enumerate(on):
        for o in on[i + 1:]:
            ahead = (sim.s[o] - sim.s[c] + length / 2) % length - length / 2
            apart = sim.lateral[o] - sim.lateral[c]
            if abs(ahead) > OVERLAP_M or abs(apart) < ALONGSIDE_M:
                continue
            side = np.sign(apart)
            goes = lambda k: drivers.paths.lateral(path[k], sim.s[k] + BESIDE_S * max(sim.v[k], 0.0)) + drivers.expert.aside[0, k]
            short = SIDE_ROOM_M - float((side * (goes(o) - goes(c))).min())
            if short > 0:
                now = drivers.expert.aside[0]
                left, right = (o, c) if side > 0 else (c, o)
                gives_left, gives_right = max(high[left] - now[left], 0.0), max(now[right] - low[right], 0.0)
                move[left] += min(max(0.5 * short, short - gives_right), gives_left)
                move[right] -= min(max(0.5 * short, short - gives_left), gives_right)
    return move


def within_reach(drivers, c: int, wanted: int, others: np.ndarray) -> int:
    """`wanted`, or the present path while moving over would take more grip than there is, or lead past the edge of the road: where
    a corner sweeps the paths apart, a car that aims at another one runs wide of both (Imola, s 2540 and s 3600), and one that is
    5 m beside a line which turns to its own side is led onto the grass (Monza, before Ascari)."""
    sim, now = drivers.race.sim, drivers.expert.path[c]
    if drivers._kept is None or wanted == now or (drivers._stranded | drivers._parking)[others].any():
        return wanted
    s, v = sim.s[c], max(sim.v[c], 1.0)
    slope = np.diff(drivers.paths.lateral(wanted, s + np.array([-STEP_M, STEP_M])))[0] / (2 * STEP_M)
    drift = v * (np.sin(sim.heading[c] - sim._theta[sim.track_id[c], sim.near[c]]) - slope)
    grip = drivers.felt[c] * float(sim.car.grip(v))
    off, push, times = drivers._easing.way(sim.lateral[c] - float(drivers.paths.lateral(wanted, s)), drift, grip)
    plan = drivers.expert.plans[wanted]
    speeds, there, at = _drive_on(drivers, plan, s, v, times)
    if wanted == LINE and (_brakes_soon(drivers, plan, s, v, times[-1] + SETTLES_S)
                           or _brakes_soon(drivers, plan, s, v, times[-1] + SETTLES_S, LIFTS) and _good_enough(drivers, now, s, v)):
        return now
    # What braking for the next corner takes is not there for moving over: a car that arrived on its path while it braked spun.
    spare = np.sqrt(np.maximum((REACH_SHARE * grip) ** 2 - np.minimum(plan.accel[at], 0.0) ** 2, 0.0))
    held = (np.abs(push + speeds**2 * plan.line.curvature[at]) < np.maximum(spare, np.abs(speeds**2 * plan.line.curvature[at]))).all()
    return wanted if held and _on_road(drivers, there, drivers.paths.lateral(wanted, there) + off) else now


def _brakes_soon(drivers, plan, s: float, v: float, within: float, brakes: float = BRAKES) -> bool:
    """Whether a car that goes back to its line would brake for a bend before it has settled there. It then arrives a little wide, a
    wheel drops off the road under braking and it spins (Imola, s 860 and 3540): it takes the bend on the path that it has."""
    _, _, at = _drive_on(drivers, plan, s, v, np.linspace(0.0, within, 9))
    return bool((plan.accel[at] < -brakes).any())


def _good_enough(drivers, path: int, s: float, v: float) -> bool:
    """Whether the bends that come next can be driven on this path about as fast as on the racing line. Where they cannot, as in the S
    bends of Suzuka, a car that is kept from its line crawls, and the queue behind it piles up."""
    slowest = [plan.speed[(s < at) & (at < s + SEES_S * v)].min(initial=v) for plan in (drivers.expert.plans[path], drivers.expert.plans[LINE])
               for at in (plan.line.station_s + drivers.paths.length * (plan.line.station_s < s),)]
    return slowest[0] > SIDE_PATH * slowest[1]


def _drive_on(drivers, plan, s: float, v: float, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(m/s, place on the lap, point of the plan) at `times` for a car that goes on as its plan has it from `v` now."""
    speeds, places, at = [v], [s], []
    for step in np.diff(times, append=times[-1]):
        k = int(np.searchsorted(plan.line.station_s, places[-1] % drivers.paths.length)) % len(plan.speed)
        at.append(k)
        places.append(places[-1] + speeds[-1] * step)
        speeds.append(max(speeds[-1] + step * float(plan.accel[k] if speeds[-1] < 1.05 * plan.speed[k] else min(plan.accel[k], 0.0)), 1.0))
    return np.array(speeds[:-1]), np.array(places[:-1]) % drivers.paths.length, np.array(at)


def _on_road(drivers, s: np.ndarray, lateral: np.ndarray) -> bool:
    """Whether a car at these places stays where the driver may be; the first one is where it is now."""
    track = drivers.race.sim.tracks[0]
    near = np.round(s / track.length * len(track.s)).astype(int) % len(track.s)
    left, right = (kept[near] for kept in drivers._kept)
    out = np.maximum(lateral - track.w_left[near] + left, right - track.w_right[near] - lateral)
    return bool((out[1:] < max(PAST_M, float(out[0]))).all())
