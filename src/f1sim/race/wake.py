"""Slipstream (less drag) and dirty air (less downforce) behind other cars.

Downforce: published FIA CFD figures for a car following 10 m and 20 m behind, front axle to front
axle (The Race, 26 Nov 2025, "Revealed: The data on F1's worsening dirty air problem"):
    2019 cars      keeps 55% at 10 m, 65% at 20 m
    2022 baseline  keeps 85% at 10 m, 95% at 20 m  (a magazine feature on issuu gives 82% and 96%)
    2025 cars      keeps 65% at 10 m, 80% at 20 m
    2026 baseline  keeps 80% at 10 m, 90% at 20 m  (projected, not measured on real cars)
An exponential through the two points gives the other distances; that shape is an ESTIMATE.

Drag: no public figure by distance was found for modern cars, so all drag numbers are ESTIMATES.
They lie between 13% directly behind (a simple model, arXiv 2503.05421) and up to 23% very close
(early-1990s car, Durham University study by J. Newbon).

Width of the wake, the build-up beside the car and the fade-out far behind are ESTIMATES too.

Side wind (`drift`, used for the corrected car only): the wake is air, so once it is behind the car the wind carries it along [P]. A car
that follows by `gap` metres at speed v meets air that was disturbed gap / v seconds ago and has moved by the crosswind times that. At
70 m/s, 30 m behind and with 4 m/s across the road that is 1.7 m, three quarters of the half-width of the wake there. No number in it is an estimate.
Left out: that the wind differs along the gap, and that the air right behind a car moves along with it for a while.

Balance (`axles`, used for the corrected car only): the loss is not even. Behind a 2010s car in the wind tunnel and in CFD
the front lost most, and the front's share of the downforce fell by up to 11% at one car length while the car lost about
38% of its downforce (J. Newbon, D. Sims-Williams, R. Dominy, SAE Int. J. Passeng. Cars 10(1), 2017, Durham University):
FRONT_SHIFT = 0.11 / 0.38 of the share per unit of downforce lost [R for that car]. That the ground effect cars of 2022-25
shift their balance by as much is an ESTIMATE; the direction, understeer in dirty air, is what drivers of those cars report.

The long tow (`tow=TOW`, used for the corrected car only): measured in 70 races of 2023-25, see docs/CALIBRATION.md, "Slipstream". On fast
straights a car gains about 2 km/h from another 1.2 to 2.5 s ahead, 100 to 200 m, where the exponentials above have faded out. The drag loss is
near * (1 + gap / 20 m) ** -power, with both numbers fitted [F]: 10% at 10 m, 7% at 30 m, 3% at 100 m, 2% at 200 m. Air that is slower
costs downforce too, so there the downforce loss is never smaller than the drag loss [P]; nearer it keeps the published figures.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from .groups import check_race, group, wrapped_gap

FULL_WAKE_M = 5.6          # one car length: closer than this the cars overlap side by side
FADE_START_M, FADE_END_M = 100.0, 150.0
WAKE_HALF_WIDTH_M = 1.0    # standard deviation of the sideways profile at the car...
WAKE_SPREAD = 0.04         # ...and how much it grows per metre behind


class WakeParams(NamedTuple):
    """Share lost by the following car, centre to centre, directly behind."""
    downforce_loss_10m: float
    downforce_loss_20m: float
    drag_loss_10m: float
    drag_loss_20m: float


ERAS: dict[str, WakeParams] = {
    "2019": WakeParams(0.45, 0.35, 0.23, 0.17),
    "2022": WakeParams(0.15, 0.05, 0.15, 0.10),
    "2025": WakeParams(0.35, 0.20, 0.18, 0.13),
    "2026": WakeParams(0.20, 0.10, 0.18, 0.13),
}
DEFAULT = ERAS["2026"]


class Tow(NamedTuple):
    near: float                # share of the drag lost right behind the car
    power: float               # of the fall with distance
    fade_start_m: float = 270.0
    fade_end_m: float = 450.0  # further than anything that was measured, only to end the search for cars


TOW = Tow(0.15, 0.9)
TOW_LENGTH_M = 20.0
FRONT_SHIFT = 0.29         # relative loss of the front's share per unit of downforce lost, see above


def axles(down: np.ndarray, front_share: float, shift: float = FRONT_SHIFT) -> tuple[np.ndarray, np.ndarray]:
    """(front, rear) downforce multipliers whose sum keeps `down` of the car's downforce, with the front losing more."""
    if not 0 < front_share < 1 or not 0 <= shift < 1:
        raise ValueError("front_share must lie between 0 and 1, shift from 0 to below 1")
    front = down * (1.0 - shift * (1.0 - down))
    return front, (down - front_share * front) / (1.0 - front_share)


def wake_effect(s: np.ndarray, lateral: np.ndarray, race: np.ndarray, active: np.ndarray,
                lap_length: np.ndarray, params: WakeParams = DEFAULT, drift: np.ndarray | None = None,
                tow: Tow | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(drag multiplier, downforce multiplier) per car, both 1 in clean air.

    Distances follow the road, so a wake bends with the corner and never reaches another road.
    With several cars ahead only the strongest wake counts. `drift`: m to the left that the wake a car meets has moved for every
    metre of gap, per following car (crosswind over speed); None for still air. `tow`: the long tow in place of `params` for the drag.
    """
    if not all(0 < loss < 1 for loss in params) or params[0] <= params[1] or params[2] <= params[3]:
        raise ValueError("wake losses must be between 0 and 1 and shrink with distance")
    lap_length = np.asarray(lap_length, dtype=np.float64)
    drift = np.zeros(len(lap_length)) if drift is None else np.asarray(drift, dtype=np.float64)
    return _wake(np.asarray(s) % lap_length, np.asarray(lateral, dtype=np.float64), drift, check_race(race),
                 np.asarray(active, dtype=np.bool_), lap_length,
                 *_decay(params.drag_loss_10m, params.drag_loss_20m),
                 *_decay(params.downforce_loss_10m, params.downforce_loss_20m), *(tow or Tow(0.0, 0.0, FADE_START_M, FADE_END_M)))


def _decay(at_10m: float, at_20m: float) -> tuple[float, float]:
    """(start, rate) of start * exp(-rate * gap) through both points."""
    return at_10m * at_10m / at_20m, float(np.log(at_10m / at_20m)) / 10.0


@njit(cache=True)
def _smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True)
def _wake(s, lateral, drift, race, active, lap_length, drag_0, drag_rate, down_0, down_rate, near, power, fade_start, fade_end):
    drag, down = np.ones(len(s)), np.ones(len(s))
    cars, starts = group(race, active)
    # Most the wake can take away in each 10 m band: lets us skip cars that cannot be the strongest
    bands = 10.0 * np.arange(int(fade_end / 10.0) + 1)
    most_drag, most_down = drag_0 * np.exp(-drag_rate * bands), down_0 * np.exp(-down_rate * bands)
    if near > 0.0:
        most_drag = near * (1.0 + bands / TOW_LENGTH_M) ** -power
        most_down = np.maximum(most_down, most_drag)
    for r in range(len(starts) - 1):
        row = cars[starts[r]:starts[r + 1]]
        for a in row:
            for b in row:
                gap = wrapped_gap(s[a], s[b], lap_length[a])
                if gap <= 0.0 or gap >= fade_end:
                    continue
                band = int(gap * 0.1)
                if 1.0 - drag[a] >= most_drag[band] and 1.0 - down[a] >= most_down[band]:
                    continue
                side = (lateral[b] + drift[a] * gap - lateral[a]) / (WAKE_HALF_WIDTH_M + WAKE_SPREAD * gap)
                shape = _smoothstep(gap / FULL_WAKE_M)
                shape *= _smoothstep((fade_end - gap) / (fade_end - fade_start))
                fall = 0.5 * side * side
                if near > 0.0:
                    slower = near * (1.0 + gap / TOW_LENGTH_M) ** -power
                    drag[a] = min(drag[a], 1.0 - shape * slower * np.exp(-fall))
                    down[a] = min(down[a], 1.0 - shape * max(down_0 * np.exp(-down_rate * gap), slower) * np.exp(-fall))
                else:
                    drag[a] = min(drag[a], 1.0 - shape * drag_0 * np.exp(-fall - drag_rate * gap))
                    down[a] = min(down[a], 1.0 - shape * down_0 * np.exp(-fall - down_rate * gap))
    return drag, down
