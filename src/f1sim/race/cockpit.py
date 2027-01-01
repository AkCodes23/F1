"""What some trained drivers see and do on top of steering, pedals and the cars around them (sights.py).

  weather   water and grip of the road under the car, and the wind
  controls  two further actions: battery (harvest, race, deploy) and brake balance, changed at most once a second
  flags     the speed allowed here and a little ahead, and whether passing is forbidden
  aware     tyres and brakes in detail, dirty air, braking points, DRS, the race, the team and the driver (awareness.py)

A model trained with some of these gets the same ones in a race. Training: rl/extras.py; races: models.py.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.power_unit import ERS_MODES, PowerUnit
from f1sim.sim.weather import Sky

from .awareness import SIZE, Awareness

SEEN = {"weather": 4, "controls": 2, "flags": 3, "aware": SIZE}   # numbers that each one adds, in this order
AHEAD_M = 150.0             # how far before a slow zone it is announced
WATER_MM, WIND_MPS, SPEED_MPS = 3.0, 10.0, 25.0    # what counts as 1
HOLD_S = 1.0                # a switch stays where it is for this long [E]
BIAS_SPAN = 0.04            # brake balance either side of the usual one [E]
HARVEST, RACE, DEPLOY = (ERS_MODES.index(name) for name in ("harvest", "race", "deploy"))


def known(extras) -> tuple[str, ...]:
    """In the fixed order; raises ValueError for a name that does not exist."""
    if unknown := set(extras) - set(SEEN):
        raise ValueError(f"no such extra: {', '.join(sorted(unknown))}")
    return tuple(name for name in SEEN if name in extras)


def extra_size(extras) -> int:
    return sum(SEEN[name] for name in known(extras))


def action_size(extras) -> int:
    return 4 if "controls" in extras else 2


class Cockpit:
    def __init__(self, sim, extras):
        self.extras, self._sim = known(extras), sim
        find = lambda kind: next((e for e in sim.effects if isinstance(e, kind)), None)
        self._sky, self._unit = find(Sky), find(PowerUnit)
        if "weather" in extras and self._sky is None or "controls" in extras and self._unit is None:
            raise ValueError("weather needs a Sky and controls need a PowerUnit in the simulation")
        self.awareness = Awareness(sim) if "aware" in self.extras else None
        self._usual = sim.car.brake_front
        self._next = np.zeros(sim.n_cars)
        self._clock = 0.0

    def look(self, limit: np.ndarray, limit_ahead: np.ndarray, no_passing: np.ndarray) -> np.ndarray:
        """(cars, extra_size). Limits in m/s, inf where there is none."""
        columns = []
        if "weather" in self.extras:
            sky = self._sky
            columns += [5 * (sky.grip - 1), sky.depth / WATER_MM, sky.headwind / WIND_MPS, sky.crosswind / WIND_MPS]
        if "controls" in self.extras:
            unit = self._unit
            columns += [(unit.ers == DEPLOY) * 1.0 - (unit.ers == HARVEST), (unit.bias - self._usual) / BIAS_SPAN]
        if "flags" in self.extras:
            v = self._sim.v
            columns += [(limit - v) / SPEED_MPS, (limit_ahead - v) / SPEED_MPS, no_passing * 1.0]
        if self.awareness:
            if "controls" in self.extras:
                self.awareness.switch_wait[:] = np.clip((self._next - self._clock) / HOLD_S, 0.0, 1.0)
            columns.append(self.awareness.look())
        return np.clip(np.column_stack(columns), -5, 5).astype(np.float32) if columns else np.zeros((self._sim.n_cars, 0), np.float32)

    def switch(self, actions: np.ndarray, cars: np.ndarray) -> None:
        """As `switch_rows`, with a row of actions for every car of the simulation."""
        self.switch_rows(actions[cars], cars)

    def switch_rows(self, actions: np.ndarray, cars: np.ndarray) -> None:
        """Set battery and brake balance from the third and fourth action of these cars. Call once per step."""
        self._clock += self._sim.dt
        if "controls" not in self.extras or not len(cars):
            return
        ready = self._next[cars] <= self._clock
        cars, wanted = cars[ready], np.clip(actions[ready, 2:4], -1, 1)
        codes = np.select([wanted[:, 0] > 1 / 3, wanted[:, 0] < -1 / 3], [DEPLOY, HARVEST], RACE)
        bias = self._usual + BIAS_SPAN * wanted[:, 1]
        self._unit.turn(cars, codes, bias)
        self._next[cars] = self._clock + HOLD_S

    def usual(self, cars: np.ndarray) -> None:
        """Switches back to normal, for a car that starts again or that the rules drive."""
        if "controls" in self.extras and len(cars):
            self._unit.turn(cars, np.full(len(cars), RACE), np.full(len(cars), self._usual))
            self._next[cars] = 0.0
