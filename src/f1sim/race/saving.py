"""Saving fuel and tyres in a race: how much each car saves, and what its driver does for it.

    saving = Saving(race); drivers = RaceDrivers(race, saving=saving)
    saving.set(3, fuel=0.5, tyres=0.0)   # by hand; with automatic=True it is reviewed at the end of every lap

Fuel: the driver lifts early and lets the car coast before it brakes. Tyres: the driver uses less of the grip.
Levels run from 0 (flat out) to 1. All sizes are estimates [E].
"""
from __future__ import annotations

import numpy as np

COAST_S = 1.0          # s of coasting before each braking point at level 1 [E]
GENTLE = 0.05          # share of the grip left unused at level 1 [E]
BRAKING = 12.0         # m/s^2 in the plan: more than air and hills slow the car, so a braking zone [E]
FUEL_RESERVE_KG = 0.5  # left at the flag [E]
FUEL_STEP = 10.0       # level added for each time the fuel runs out "1" too early; 5% short adds 0.5 [E]
WORN_OUT = 1.0         # wear at the flag above which a car that will not stop again saves its tyres
TYRE_STEP = 2.0        # level for each unit of wear too much [E]


class Saving:
    def __init__(self, race, automatic: bool = True):
        if race.sim.wearing is None:
            raise ValueError("saving fuel or tyres needs a race with wearing=True")
        n = race.sim.n_cars
        self.race, self.automatic = race, automatic
        self.fuel, self.tyres = np.zeros(n), np.zeros(n)
        self._lap = race.laps_done.copy()
        self._fuel_then, self._wear_then = race.sim.condition.state.fuel.copy(), self._wear()

    def set(self, c, fuel: float | None = None, tyres: float | None = None) -> None:
        """Levels of car(s) c; None leaves one alone. An automatic review may change them at the end of the lap."""
        for name, level in (("fuel", fuel), ("tyres", tyres)):
            if level is not None and not 0 <= level <= 1:  # also catches NaN
                raise ValueError(f"{name} must be between 0 and 1, got {level}")
        if fuel is not None:
            self.fuel[c] = fuel
        if tyres is not None:
            self.tyres[c] = tyres

    @property
    def grip(self) -> np.ndarray:
        """Share of the grip that each driver uses."""
        return 1 - GENTLE * self.tyres

    def coasting(self, v: np.ndarray, to_braking: np.ndarray) -> np.ndarray:
        """Cars that should be off the throttle, `to_braking` metres before their braking point."""
        return to_braking < COAST_S * self.fuel * v

    def update(self) -> None:
        """Once per step: review every car that has just finished a lap."""
        laps = self.race.laps_done
        done = laps > self._lap
        if not done.any():
            return
        fuel, wear = self.race.sim.condition.state.fuel, self._wear()
        burnt, worn = self._fuel_then - fuel, wear - self._wear_then
        if self.automatic:
            judged = done & (laps > 1) & (worn >= 0)  # not after the standing start or with tyres fitted on this lap
            self.review(np.where(judged, burnt, np.nan), np.where(judged, worn, np.nan), self.race.laps - laps)
        self._fuel_then = np.where(done, fuel, self._fuel_then)
        self._wear_then, self._lap = np.where(done, wear, self._wear_then), laps.copy()

    def review(self, burnt: np.ndarray, worn: np.ndarray, laps_to_go: np.ndarray) -> None:
        """New levels from the kg and the wear of the last lap; a car with NaN there keeps its levels."""
        left = np.maximum(self.race.sim.condition.state.fuel - FUEL_RESERVE_KG, 0.01)
        short = burnt * laps_to_go / left - 1
        more = np.clip(self.fuel + FUEL_STEP * short, 0, 1)
        self.fuel = np.where(np.isfinite(short), more, self.fuel)
        excess = self._wear() + worn * laps_to_go - WORN_OUT
        needed = np.clip(self.tyres + TYRE_STEP * excess, 0, 1) * self._to_the_flag()
        self.tyres = np.where(np.isfinite(excess), needed, self.tyres)

    def _to_the_flag(self) -> np.ndarray:
        """Cars whose tyres have to last: no pit stops in this race, or a stop made already."""
        pits = self.race.pits
        return np.ones(len(self.fuel), dtype=bool) if pits is None else (pits.stops > 0) & (pits.calls < 0)

    def _wear(self) -> np.ndarray:
        state = self.race.sim.condition.state
        return np.maximum(state.wear_front, state.wear_rear)

    def channels(self) -> tuple:
        from f1sim.sim.telemetry import Channel
        return (Channel("fuel_saving", "race", "%", "how early the driver lifts to save fuel", lambda p: 100 * self.fuel),
                Channel("tyre_saving", "race", "%", "how gently the driver corners to save tyres", lambda p: 100 * self.tyres))


def metres_to_braking(accel: np.ndarray, gap: float) -> np.ndarray:
    """For each point of a closed plan (`gap` metres apart): distance to the start of the next braking zone, 0 inside."""
    starts = np.flatnonzero(accel < -BRAKING)
    if not len(starts):
        return np.full(len(accel), np.inf)
    places = np.append(starts, starts[0] + len(accel))
    here = np.arange(len(accel))
    return gap * (places[np.searchsorted(places, here)] - here)
