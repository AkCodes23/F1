"""What each car shows of its own state: open flap, hot brakes, lost nose, flashing rear light, smoking tyres, sparks.

Read from the simulation after a step, never written. Without an effect that computes something it stays off.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.damage import Damage
from f1sim.sim.flat_spots import FlatSpots
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.ride import Ride
from f1sim.sim.weather import Sky

DARK_C, WHITE_C = 520.0, 1050.0       # carbon discs begin to glow, and are nearly white [P: glow of a hot body, roughly]
FLASH_HZ = 4.0                        # of the rear light in the rain and while the battery charges at speed [E]
NOSE_GONE = 0.5                       # share of the front wing broken from which it is drawn as lost [E]
FLAP_S = 0.12                         # the flap opens in about this long [E]
SPARKS_FROM_N, SPARKS_FULL_N = 1500.0, 12000.0   # carried by the plank [E]
SLIDE_FROM, SLIDE_FULL = 0.10, 0.35   # rad between where the car points and where it goes [E]
HARVEST_FROM_W, HARVEST_FROM_MPS = 60e3, 55.0


class CarState:
    def __init__(self, sim):
        self.sim = sim
        find = lambda kind: next((e for e in getattr(sim, "effects", ()) if isinstance(e, kind)), None)
        self._damage, self._spots, self._unit, self._ride, self._sky = map(find, (Damage, FlatSpots, PowerUnit, Ride, Sky))
        self.flap, self._clock = np.zeros(sim.n_cars), 0.0

    def flaps(self, dt: float) -> np.ndarray:
        """0 shut .. 1 open."""
        self.flap += np.clip(np.asarray(self.sim.drs, float) - self.flap, -dt / FLAP_S, dt / FLAP_S)
        return self.flap

    def brakes(self) -> np.ndarray:
        """(cars, 2) glow of the front and rear discs, 0 dark .. 1 white."""
        condition = self.sim.condition
        if condition is None:
            return np.zeros((self.sim.n_cars, 2))
        discs = np.column_stack([condition.state.disc_front, condition.state.disc_rear])
        return np.clip((discs - DARK_C) / (WHITE_C - DARK_C), 0, 1)

    def noses(self) -> np.ndarray:
        """1 where the front wing is gone."""
        return np.zeros(self.sim.n_cars) if self._damage is None else (self._damage.nose >= NOSE_GONE) * 1.0

    def lamps(self, dt: float) -> np.ndarray:
        """The rear light, 0..1: it flashes on a wet road, and in the dry while the motor charges the battery at speed."""
        self._clock = (self._clock + dt) % 60.0
        on = np.full(self.sim.n_cars, self.wet)
        if self._unit is not None:
            on |= (self._unit.harvest_w > HARVEST_FROM_W) & (np.abs(self.sim.v) > HARVEST_FROM_MPS)
        return on * (1.0 if (self._clock * FLASH_HZ) % 1.0 < 0.5 else 0.08)

    @property
    def wet(self) -> bool:
        return self._sky is not None and (self._sky.weather.rain > 0 or float(np.max(self._sky.depth)) > 0.05)

    def smoke(self) -> np.ndarray:
        """(cars, 4) 0..1, how much each tyre smokes: standing still under braking, or sliding sideways."""
        v = np.abs(self.sim.v)
        slide = np.arctan2(np.abs(self.sim.vy), np.maximum(v, 1.0))
        side = np.clip((slide - SLIDE_FROM) / (SLIDE_FULL - SLIDE_FROM), 0, 1) * np.clip((v - 8) / 15, 0, 1)
        made = np.repeat(side[:, None], 4, axis=1) * (0.5, 0.5, 1.0, 1.0)
        if self._spots is not None:
            made = np.maximum(made, self._spots.locked * np.clip((v - 8) / 20, 0, 1)[:, None])
        return made * (0.0 if self.wet else 1.0)

    def dust(self) -> np.ndarray:
        """0..1, how much a car throws up beside the road."""
        s = self.sim
        beyond = np.maximum(s.lateral - s.left, -s.lateral - s.right)
        return np.clip((beyond - 0.8) / 1.5, 0, 1) * np.clip((np.abs(s.v) - 8) / 40, 0, 1) * (0.0 if self.wet else 1.0)

    def sparks(self) -> np.ndarray:
        """0..1, how hard the plank grinds along the road."""
        if self._ride is None:
            return np.zeros(self.sim.n_cars)
        load = self._ride.touching.sum(axis=1)
        return np.clip((load - SPARKS_FROM_N) / (SPARKS_FULL_N - SPARKS_FROM_N), 0, 1) * (np.abs(self.sim.v) > 40)
