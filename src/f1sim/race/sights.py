"""What a driver who races others sees: the road and its own car (BatchSim.observe), the cars around it, and how its
last section compares with its best and its last time there, and what is left of its tyres, fuel and battery. The same numbers in training and in a race."""
from __future__ import annotations

import numpy as np

from f1sim.sim.batch import observation_size

from .neighbours import FEATURES, nearest_cars
from .sections import Sections

NEAREST = 2                 # cars ahead, and as many behind
SIGHT_M = 120.0
SCALE = np.array([1 / 25, 1 / 8, 1 / 15, 1 / 15, 1.0])  # brings a car's columns to about -1..1 when it matters
FADE_M = 30.0               # a car this far away counts a third; far ones would drown the road in a bend
DELTA_SCALE = 3.0           # a third of the time lost is 1
MOST_SEEN = 1.5
OTHERS = 2 * NEAREST * FEATURES
OWN = 4                     # grip of the front and rear tyres, fuel and battery
EXTRA = OTHERS + 2 + OWN
FULL_KG = 100.0


def sight_size(car) -> int:
    return observation_size(car) + EXTRA


def sized(around: np.ndarray) -> np.ndarray:
    """`nearest_cars` in numbers for a network: smaller for a car further away, and nothing at SIGHT_M, as without one."""
    far = np.hypot(around[..., 0], around[..., 1])
    near = np.exp(-far / FADE_M) * np.maximum(1 - far / SIGHT_M, 0.0)
    out = np.clip(around * SCALE * near[..., None], -MOST_SEEN, MOST_SEEN)
    out[..., -1] = around[..., -1]  # whether there is a car stays a plain yes or no
    return out


def look(sim, race: np.ndarray, present: np.ndarray, sections: Sections, cars: np.ndarray | None = None, seen=None) -> np.ndarray:
    """float32 (cars, sight_size). `race`: which race each car is in. `present`: cars that the others can meet.
    `seen`: the cars as others see them, from reaction.py; None: as they are."""
    cars = np.arange(sim.n_cars) if cars is None else cars
    around = nearest_cars(sim.x, sim.y, sim.heading, sim.v, sim.vy, sim.s, race, present, sim._length[sim.track_id],
                          NEAREST, SIGHT_M, seen)[cars]
    delta = np.clip(DELTA_SCALE * np.column_stack([sections.to_best, sections.to_last])[cars], -MOST_SEEN, MOST_SEEN)
    extra = np.column_stack([sized(around).reshape(len(cars), OTHERS), delta, _own_state(sim)[cars]])
    return np.column_stack([sim.observe(cars), np.clip(extra, -5, 5)]).astype(np.float32)


def _own_state(sim) -> np.ndarray:
    """What a driver feels of the tyres and reads off the wheel, each about -1..1."""
    if sim.condition is None:
        return np.zeros((sim.n_cars, OWN))
    out, state = sim.condition.outputs, sim.condition.state
    full = np.array([p.store_capacity for p in sim.condition.car_params])
    return np.column_stack([5 * (out.grip_front - 1), 5 * (out.grip_rear - 1), state.fuel / FULL_KG, state.charge / full])
