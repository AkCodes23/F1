"""Drivers are not machines: laps differ a little, now and then one brakes late and runs wide, and heat tires them.

[M] From one lap to the next a driver's time varies by 0.25% (median of 454 drivers' races in 23 races of 2024 and 2025, OpenF1, each lap
    against its neighbours, half of the drivers between 0.19 and 0.33%). Traffic is in that figure, so less is taken here.
[E] everything about mistakes and fatigue. There is no public count of small mistakes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SOON_S = 0.6           # s before the braking point at which a mistake begins [E]
LATE_S, WIDE_S = 1.6, 2.4    # braking late, then running wide and waiting with the throttle [E]
ALONE_M = 25.0         # no mistake with a car this near: it must not cause crashes [E]
TIRED_AFTER_S, TIRED_OVER_S = 3600.0, 3600.0   # fatigue begins after an hour and is complete after two [E]
WARM_C, HOT_C = 25.0, 35.0     # air temperature without and with all of it [E]


@dataclass(frozen=True)
class FormParams:
    spread: float = 0.004         # share of grip from lap to lap; times about 0.45 it is lap time [F] to [M] above
    unsteadiest: float = 1.7      # times that for the least steady driver, the steadiest has 0.6 [M]
    mistakes_per_lap: float = 0.08      # [E] one in twelve laps
    late: float = 0.02            # share of grip by which the driver expects too much [E]
    slower: float = 0.05          # ...and then has too little of for the throttle [E]
    wide_m: float = 0.7           # off the line; the car stays on the road [E]
    tired_spread: float = 1.0     # times more spread, and twice that in mistakes, for the most tired driver [E]
    tired_pace: float = 0.004     # share of grip lost by the most tired driver [E]

    def __post_init__(self):
        if any(not np.isfinite(v) or v < 0 for v in vars(self).values()) or self.mistakes_per_lap > 1:
            raise ValueError("values cannot be negative, and at most one mistake a lap")
        if max(self.spread, self.late, self.slower, self.tired_pace) > 0.1 or self.wide_m > 1.5:
            raise ValueError("these are small differences: at most 0.1 of the grip and 1.5 m")


class Form:
    """`grip`: share of the usual grip that each driver uses now. `mistaken`: in the middle of a mistake."""

    def __init__(self, drivers, who: np.ndarray, params: FormParams = FormParams()):
        """`who` (bool per car): drivers that are human in this way; trained models are not."""
        race = drivers.race
        n = race.sim.n_cars
        self._drivers, self.params, self.who = drivers, params, np.asarray(who, dtype=bool)
        self._rng = np.random.default_rng([race.seed, 5])
        self._spread = params.spread * self._rng.uniform(0.6, params.unsteadiest, n)
        self._lap, self._extra = np.full(n, -1), np.zeros(n)
        self._since, self._side = np.full(n, np.inf), np.zeros(n)
        self._near = np.zeros(n, dtype=bool)
        self.mistakes = np.zeros(n, dtype=np.int64)
        self.mistaken, self.grip = np.zeros(n, dtype=bool), np.ones(n)

    def tired(self) -> float:
        """0 fresh, 1 at the end of a long hot race."""
        sky = self._drivers._sky
        heat = 0.0 if sky is None else np.clip((sky.weather.air_temp - WARM_C) / (HOT_C - WARM_C), 0.0, 1.0)
        return float(heat * np.clip((self._drivers.race.t - TIRED_AFTER_S) / TIRED_OVER_S, 0.0, 1.0))

    def update(self) -> None:
        """Once per step, before the drivers act."""
        race, p, tired = self._drivers.race, self.params, self.tired()
        self._since += race.sim.dt
        for c in np.flatnonzero(race.laps_done != self._lap):  # every lap is another one
            self._lap[c] = race.laps_done[c]
            self._extra[c] = np.clip(self._rng.normal(), -2, 2) * self._spread[c] * (1 + p.tired_spread * tired)
        self._look_for_mistakes(p.mistakes_per_lap * (1 + 2 * p.tired_spread * tired))
        late, self.mistaken = self._since < LATE_S, self._since < LATE_S + WIDE_S
        slip = np.where(late, p.late, np.where(self.mistaken, -p.slower, 0.0))
        self.grip = np.where(self.who, 1 + self._extra + slip - p.tired_pace * tired, 1.0)

    def _look_for_mistakes(self, per_lap: float) -> None:
        drivers = self._drivers
        race, sim, corners = drivers.race, drivers.race.sim, drivers._corners
        chance = per_lap / max(len(corners.starts), 1)
        for c in np.flatnonzero(self.who & race.running & ~sim.held):
            to_braking, turn = corners.ahead_of(sim.s[c])
            near = to_braking < SOON_S * max(sim.v[c], 1.0)
            new, self._near[c] = near and not self._near[c], near
            if new and race.laps_done[c] > 0 and self._rng.random() < chance and self._alone(c):
                self._since[c], self._side[c] = 0.0, -turn
                self.mistakes[c] += 1

    def _alone(self, c: int) -> bool:
        race, length = self._drivers.race, self._drivers.paths.length
        away = np.abs((race.sim.s - race.sim.s[c] + length / 2) % length - length / 2)
        away[c] = np.inf
        return bool((away[~race.absent] > ALONE_M).all()) and np.isinf(self._drivers.control.speed_limit[c])

    def aside(self, dt_ahead: float = 0.0) -> np.ndarray:
        """(3, cars): m to the left of the line, m/s and m/s^2, for a car that runs wide: out and back again."""
        t = self._since + dt_ahead - LATE_S
        w = 2 * np.pi / WIDE_S
        size = np.where((t > 0) & (t < WIDE_S), 0.5 * self.params.wide_m * self._side, 0.0)
        t = np.where(np.isfinite(t), t, 0.0)
        return size * np.array([1 - np.cos(w * t), w * np.sin(w * t), w**2 * np.cos(w * t)])
