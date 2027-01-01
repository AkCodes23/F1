"""What a trained driver in a real race is told, from the race itself: awareness.py has the list, rl/tales.py the training for it.

    briefing = Briefing(drivers, awareness); briefing.update()   # once per step, before the drivers look

The style and the character stay as whoever sets up the race wrote them into `awareness.told`: 0 is an average driver. What is at stake
begins with what `awareness.told` says when the race is set up, 0.5 as made, and moves with the place: more in the points, less behind.
"""
from __future__ import annotations

import numpy as np

from .awareness import Awareness
from .saving import FUEL_RESERVE_KG
from .stint_search import form_of, legal

FUEL_MARGIN = 0.05      # share of the fuel still needed that is shown as 1, as in training
AT_STAKE = (1, 10, 11, 16), (0.25, 0.1, -0.1, -0.25)    # by place: a lead and points can be lost, a place behind them costs nothing [E]
RATE_AFTER_M = 3000.0   # with less road behind it than this, a car's use of fuel says nothing yet


class Briefing:
    def __init__(self, drivers, awareness: Awareness):
        self._drivers, self._aware, race = drivers, awareness, drivers.race
        awareness.detection = race.detection
        if drivers.orders:
            awareness.told.mate[:] = drivers.orders.mate
        self._one_race = np.zeros(race.sim.n_cars, dtype=np.int64)
        self._fuel, self._from = race.sim.condition.state.fuel.copy(), race.distance.copy()
        self.stake = awareness.told.stake.copy()       # of each driver, before its place in the race counts
        self._stops, self._must_stop = np.full(race.sim.n_cars, -1), np.zeros(race.sim.n_cars)

    def update(self) -> None:
        drivers, race, aware, told = self._drivers, self._drivers.race, self._aware, self._aware.told
        saving, orders, pits = drivers.saving, drivers.orders, race.pits
        told.position[:] = np.where(race.order.position > 0, race.order.position, race.sim.n_cars)
        told.stake[:] = np.clip(self.stake + np.interp(told.position, *AT_STAKE), 0.0, 1.0)
        told.laps_left[:] = np.maximum(race.laps - race.laps_done, 0)
        told.push[:] = -np.maximum(saving.fuel, saving.tyres) if saving else 0.0
        told.strikes[:], told.penalty[:] = getattr(drivers.control, "warnings", 0.0), getattr(drivers.control, "time_penalty", 0.0)
        told.blue[:] = drivers.control.blue
        told.fuel[:] = self._fuel_to_spare()
        if pits:
            told.stop[:] = pits.calls >= 0
            told.must_stop[:] = self._has_to_stop()
        aware.eligible = race.eligible
        aware.meet(self._one_race, ~race.absent)
        told.let_by[:] = self._orders() if orders else 0.0
        aware.live()
        aware.corners.update(race.t, race.sim.s, race.sim.v)

    def _orders(self) -> np.ndarray:
        """1: let the team-mate by. -1: he is the next car ahead, and nobody told him to do that, so stay behind him."""
        orders, first = self._drivers.orders, self._aware.nearest()[:, 0]
        if not getattr(orders, "holds", False):
            return orders.asked * 1.0
        behind = (self._aware.told.mate >= 0) & (first == self._aware.told.mate)
        return np.where(orders.asked, 1.0, -1.0 * (behind & ~orders.asked[orders.mate]))

    def _fuel_to_spare(self) -> np.ndarray:
        race, fuel = self._drivers.race, self._drivers.race.sim.condition.state.fuel
        driven = race.distance - self._from
        to_go = np.maximum(race.laps * race.sim.tracks[0].length - race.distance, 0.0)
        needed = (self._fuel - fuel) / np.maximum(driven, 1.0) * to_go
        over = (fuel - FUEL_RESERVE_KG - needed) / np.maximum(FUEL_MARGIN * needed, 1e-3)
        return np.where((driven > RATE_AFTER_M) & (needed > FUEL_RESERVE_KG), np.clip(over, -1, 1), 0.0)

    def _has_to_stop(self) -> np.ndarray:
        """1 for a car that has raced on one kind of dry tyre so far, which the rules do not allow for a whole race."""
        pits, kind = self._drivers.race.pits, self._drivers.race.sim.condition.state.compound
        for c in np.flatnonzero(pits.stops != self._stops):
            self._must_stop[c] = not legal(form_of([*pits.used[c], int(kind[c])]), 0)
            self._stops[c] = pits.stops[c]
        return self._must_stop


__all__ = ["Briefing"]
