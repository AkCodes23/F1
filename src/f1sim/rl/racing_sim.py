"""The simulation under racing.py: one circuit with the car, the tyres and the air of its real race."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import Damage
from f1sim.sim.expert import plan_for
from f1sim.sim.full import all_effects
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.practice import World
from f1sim.sim.weather import Weather
from f1sim.track.facts import FACTS


def wrapped(gap, length: float):
    return (gap + length / 2) % length - length / 2


def race_sim(track: str, n_cars: int, car: str, seed: int) -> BatchSim:
    """The simulation of race/full_race.py, without chance failures: a driver cannot learn anything from those."""
    weather = replace(Weather(), altitude=FACTS[track].altitude_m)
    effects = [e for e in all_effects(weather, seed, car == CORRECTED) if not isinstance(e, Damage)]
    sim = BatchSim([track], n_cars, race_car(car, track, weather.density), wearing=True, effects=effects)
    sim.free_drive = True
    if car == CORRECTED:
        next(e for e in sim.effects if isinstance(e, PowerUnit)).set_mode(slice(None), ers="race")
    return sim


def line_offsets(track: str, sim: BatchSim) -> np.ndarray:
    """m left of the centreline of the racing line, at every station of the road."""
    line = plan_for(track, sim.car, fast=True, world=World.of(sim)).line
    order = np.argsort(line.station_s)
    return np.interp(sim.tracks[0].s, line.station_s[order], line.offset[order], period=sim.tracks[0].length)
