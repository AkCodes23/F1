"""Race drivers with the features of realism.py: they make way, start with a clutch, have good and bad laps, and follow team orders.

Every feature joins through a method of RaceDrivers or ObedientDrivers that is there already. With all of them off, these
drivers are ObedientDrivers to the last bit.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.setup import tuned
from f1sim.sim.flat_spots import FlatSpots
from f1sim.sim.garage import Garage
from f1sim.sim.hands import in_this_air
from f1sim.sim.own_plans import fit_plans
from f1sim.sim.team_cars import TeamCars

from .control import ObedientDrivers, RaceControl
from .form import Form
from .giving_way import GivingWay
from .paths import LEFT, LINE, RIGHT
from .pedal_feel import PedalFeel
from .radio import Radio
from .starts import Starts
from .team_orders import TeamOrders
from .warming import Warming


class RacingDrivers(ObedientDrivers):
    def __init__(self, race, control: RaceControl, has_model: np.ndarray | None = None,
                 aggressive: bool = False, **options):
        """`has_model` (bool per car): cars of trained models, which have no bad days."""
        super().__init__(race, control, aggressive=aggressive, **options)
        n, real = race.sim.n_cars, race.realism
        self.rules = np.ones(n, dtype=bool)   # False for a car that a person drives
        self.starts = race.starts = Starts(race) if real.starts else None
        self._human = ~has_model if has_model is not None else np.ones(n, dtype=bool)
        self.form = Form(self, self._human) if real.form else None
        spots = next((e for e in race.sim.effects if isinstance(e, FlatSpots)), None)
        self.feet = PedalFeel(race, spots) if real.lock_ups and spots is not None and spots.params.brake_locks else None
        self.orders = TeamOrders(self) if real.team_orders else None
        self.way = GivingWay(self) if real.blue_flags or real.team_orders else None
        self.radio = Radio(self) if real.radio else None
        self.warming = Warming(self) if real.formation_lap and hasattr(control, "warms") else None
        self._nobody = np.zeros(n, dtype=bool)
        self._begun = 1 if self.starts else 0
        self.know_cars()

    def know_cars(self) -> None:
        """Every driver plans with its own car where they differ by team or set-up. Call it again after a set-up was changed."""
        sim = self.race.sim
        teams, garage = (next((e for e in sim.effects if isinstance(e, kind)), None) for kind in (TeamCars, Garage))
        if teams is None:
            return
        car = in_this_air(sim)
        cars = [car] * sim.n_cars if garage is None else [tuned(car, setup) for setup in garage.setups]
        fit_plans(self.expert, sim.roads[0], cars, teams.cars)

    def act(self) -> np.ndarray:
        race = self.race
        if race.pits is not None:
            self.rules = ~race.pits.own_call
        if self.starts and self.starts.count != self._begun:
            self._line_up()
        if self.orders:
            self.orders.update()
        if self.way:
            asked = self.orders.asked if self.orders else self._nobody
            self.way.update(asked, self.orders.mate if self.orders else np.full(len(asked), -1))
        if self.form:
            self.form.update()
        if self.radio:
            self.radio.update()
        if self.warming:
            self.warming.update(self.control.warms)
            self.control.effort = self.warming.effort
        actions = self.launched(super().act())
        return self.feet.apply(actions, self._human & self.rules) if self.feet else actions

    def launched(self, actions: np.ndarray, by_hand: int | None = None) -> np.ndarray:
        """What a start leaves of `actions`. Asking twice changes nothing."""
        return self.starts.apply(actions, by_hand) if self.starts else actions

    def _line_up(self) -> None:
        """A further start from the grid: off in two columns again."""
        sim, self._begun = self.race.sim, self.starts.count
        self.expert.path[:] = np.where(sim.lateral > 0.5 * (sim.left - sim.right), LEFT, RIGHT)
        self._defends[:] = 0

    @property
    def making_way(self) -> np.ndarray:
        """Cars that leave the racing line for a faster one now."""
        return self.way.wanted if self.way else self._nobody

    def _lets_by(self, o: int) -> bool:
        return self.way is not None and self.way.wanted[o] and self.way.side[o] != LINE

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        self._seen_by_c = ahead
        path = super()._wanted(c, others, ahead)
        if self.orders:
            path = self.orders.path(c, others, ahead, path)
        return self.way.path(c, others, ahead, path) if self.way else path

    def _may_defend(self, c: int) -> bool:
        if self.orders and self.orders.threatens(c, self._seen_by_c):
            return False
        return not self.making_way[c] and super()._may_defend(c)

    def _pit_entry(self, c: int) -> float:
        most = super()._pit_entry(c)
        return min(most, self.way.ease(c)) if self.way else most

    def _windy(self):
        grip = super()._windy()
        return grip * self.form.grip if self.form else grip

    def _keep_on_road(self, v: np.ndarray) -> None:
        if self.form and self.form.mistaken.any() and self.expert.releases_brakes:  # else nothing keeps it on the road
            self.expert.aside = self.expert.aside + self.form.aside()
        if self.warming:
            self.expert.aside = self.expert.aside + self.warming.aside
        super()._keep_on_road(v)

    def _undisturbed(self, ahead: np.ndarray) -> np.ndarray:
        calm = super()._undisturbed(ahead)
        return calm & ~self.form.mistaken if self.form else calm
