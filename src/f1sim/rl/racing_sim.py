"""The simulation under racing.py: one circuit with the car, the tyres and the air of its real race."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.crash import CrashParams
from f1sim.sim.damage import Damage, DamageParams
from f1sim.sim.expert import plan_for
from f1sim.sim.full import all_effects
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.practice import World
from f1sim.sim.weather import Weather
from f1sim.track.facts import FACTS


def wrapped(gap, length: float):
    return (gap + length / 2) % length - length / 2


# Contact breaks things as in a race. What breaks by chance, or by the kerbs of a whole race, does not: nobody can learn from that in a minute.
BY_CONTACT = DamageParams(engine=0.0, gearbox=0.0, brakes=0.0, hydraulics=0.0, puncture=0.0, worn_puncture=0.0, strike_from=1e9, sided=True)


def race_sim(track: str, n_cars: int, car: str, seed: int) -> BatchSim:
    """The simulation of race/full_race.py, without chance failures. Who finds a contact says what it breaks, see racing.py."""
    weather = replace(Weather(), altitude=FACTS[track].altitude_m)
    broken = [Damage(BY_CONTACT, seed, CrashParams())] if car == CORRECTED else []
    effects = [new for e in all_effects(weather, seed, car == CORRECTED) for new in (broken if isinstance(e, Damage) else [e])]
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
