"""The pit lane outside a race: cars wait in front of their garage until they are sent out, and get tyres and fuel there.

The drive along the lane is that of PitStops; only what happens at the box differs. The two cars of a team share a place,
and a waiting car is in nobody's way.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.power_unit import PowerUnit

from .pitstops import QUEUE_M, PitStops

ROOM_M = 25.0     # no car is sent out in front of one that comes along the lane this near [E]


class Garages(PitStops):
    """`parked`: cars at their garage. Every car starts there. `calls` as in PitStops: cars that will come in."""

    def __init__(self, race):
        super().__init__(race, race.pits.model)
        self.parked = np.ones(race.sim.n_cars, dtype=bool)
        self._unit = next((e for e in race.sim.effects if isinstance(e, PowerUnit)), None)
        for c in range(race.sim.n_cars):
            self.park(c)

    def park(self, c: int) -> None:
        """Put the car in front of its garage at once."""
        self.inside[c] = self.race.sim.held[c] = self.parked[c] = True
        self._d[c], self._served[c], self._join[c] = self.lane.box_d[self._box(c)], False, 0.0
        self.calls[c] = -1
        self._carry(c, self._d[c], 0.0)

    def clear(self, c: int) -> bool:
        """Whether the car can pull out of its place now."""
        behind = self._d[c] - self._d[self.inside & ~self.parked]
        return not ((behind > -QUEUE_M) & (behind < ROOM_M)).any()

    def send(self, c: int, compound: int, fuel: float, wear: tuple[float, float] = (0.0, 0.0)) -> None:
        """Out on these tyres, with a full battery."""
        condition = self.race.sim.condition
        condition.pit_stop(c, compound)
        if any(wear):
            condition.wear_in(c, *wear)
        condition.state.fuel[c] = fuel
        condition.state.charge[c] = condition.car_params[c].store_capacity
        self.parked[c], self._served[c], self._fitted_at[c] = False, True, round(self._laps_at_exit(c))

    def drive(self, c: int, ers: str) -> None:
        """Set how the car uses its battery from here on."""
        if self._unit is not None:
            self._unit.set_mode(c, ers=ers)

    def before_step(self) -> None:
        """Nobody plans stops here."""

    def _move(self, c: int) -> None:
        if not self.parked[c]:
            super()._move(c)

    def _serve(self, c: int) -> None:
        self.parked[c] = True
        self.calls[c] = -1

    def _queue_end(self, c: int, d: float) -> float:
        inside, self.inside = self.inside, self.inside & ~self.parked
        end = super()._queue_end(c, d)
        self.inside = inside
        return end
