"""A Race with everything simulated, on the car and in the air that belong to the circuit: for the window and for seasons."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Sequence

import numpy as np

from f1sim.car.condition_params import ConditionParams
from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, NEXT, race_car
from f1sim.car.setup import Setup
from f1sim.sim.climate import RoadHeat, circuit_weather
from f1sim.sim.cooling import Cooling
from f1sim.sim.engine_age import EngineAge
from f1sim.sim.full import IN_RACES, all_effects
from f1sim.sim.garage import Garage
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.team_cars import TeamCars
from f1sim.sim.weather import Sky, Weather
from f1sim.track.facts import FACTS
from f1sim.track.road import load_road

from .drs_lines import DETECTION_2025
from .pit_box import PitBoxes
from .race import Race
from .realism import NOTHING, RACE_DAY, Realism
from .roster import field_cars
from .slow_stops import SlowStops
from .tyre_plans import stint_model
from .wake import FRONT_SHIFT, TOW

FUEL_PER_KM, SPARE_KG = 0.34, 2.0  # kg; measured at Spielberg, and what is left at the flag [E]
# The corrected car with RACE_DAY burnt a median 0.296 (Monza), 0.305 (Spielberg) and 0.287 kg/km (Silverstone) on green laps [M],
# docs/BUG_HUNT_2026-12-20.md, and winners had 23 to 31 kg left with 0.34. The highest of the three, rounded up. Needs the laptop check
CORRECTED_FUEL_PER_KM = 0.31
FUEL_PER_KM_2026 = 0.23  # its tank of 70 kg over a race distance [R]


def openings_for(cooling: float, opening_air: float) -> float:
    """How far teams open the bodywork for air that cools this well: enough to make up for it, as far as it goes [P]."""
    return float(np.clip((1 / cooling - 1) / opening_air, 0.0, 1.0))


def full_race(track: str, cars: int, laps: int, car: str = CORRECTED, weather: Weather | None = None, seed: int = 0,
              order: Sequence[int | None] | None = None, realism: Realism | None = None,
              engine_wear: Sequence[float] | None = None, setups: Sequence[Setup] | None = None) -> Race:
    """Cars that drivers were trained on race without the corrections, at sea level, as they did in training. `realism`: by
    default RACE_DAY for the corrected car and nothing for the others; the drivers of conduct.py and models.py act on it.
    Without `weather` the corrected car and that of 2026 get the usual one of the circuit, and a road that follows the sun; others get Weather().
    `engine_wear`: of each car's engine, 0 new to 1, in a season that counts parts (components.py).
    `setups`: one for each car, as changes from the car of the circuit (practice.py)."""
    corrected = car in (CORRECTED, NEXT)
    realism = realism or (RACE_DAY if corrected else NOTHING)
    usual_day = corrected and weather is None
    weather = weather or (circuit_weather(track) if usual_day else Weather())
    if corrected and not weather.altitude:
        weather = replace(weather, altitude=FACTS[track].altitude_m)
    usual = replace(weather if usual_day else Weather(), altitude=weather.altitude).density  # the air the wings were chosen for
    if realism.team_cars and car != CORRECTED:
        raise ValueError(f"the teams' cars are measured against {CORRECTED!r}, not {car!r}")
    effects = all_effects(weather, seed, corrected, lock_ups=realism.lock_ups, rules_2026=car == NEXT, **(IN_RACES if corrected else {}))
    if realism.team_cars:  # after the tyres of the circuit, and after Garage, which checks its set-ups against the car of the simulation
        effects.insert(1 + next(i for i, e in enumerate(effects) if isinstance(e, Garage)), TeamCars(field_cars(cars)))
    if usual_day:
        effects.insert(-1, RoadHeat(track))
    if engine_wear is not None:
        effects.insert(-1, EngineAge(engine_wear))  # after Damage, and Ride stays last
    race = Race(track, cars, laps, race_car(car, track, usual), wearing=True, seed=seed, pits=True,
                fuel=race_fuel(track, laps, car), order=order, effects=effects,
                stint_model=partial(stint_model, track) if corrected else None)
    race.realism = realism
    if setups is not None:
        garage = next(e for e in race.sim.effects if isinstance(e, Garage))
        for c, setup in enumerate(setups):
            garage.fit(c, setup)
    if corrected:
        race.wake_shift = FRONT_SHIFT  # after the training round of 2026-12-21: understeer in dirty air
        race.wake_tow = TOW
        race.wake_wind = next(e for e in race.sim.effects if isinstance(e, Sky))
        engine = next(e for e in race.sim.effects if isinstance(e, Cooling))
        engine.fit(slice(None), openings_for(weather.cooling, engine.params.opening_air))
    if race.realism.slow_stops:
        race.pits.stand = SlowStops(race, race.realism.pit_crew)
    if race.realism.pit_crew:
        race.pits.boxes = PitBoxes(race)
    if car == CORRECTED:  # that of 2026 has its own motor and plan (sim/motor_2026.py)
        if track in DETECTION_2025:
            race.detect_at(DETECTION_2025[track])
        next(e for e in race.sim.effects if isinstance(e, PowerUnit)).set_mode(slice(None), ers="race")
    return race


def race_fuel(track: str, laps: int, car: str = CORRECTED) -> float:
    """kg for the race, and no more than the tank holds."""
    per_km = {CORRECTED: CORRECTED_FUEL_PER_KM, NEXT: FUEL_PER_KM_2026}.get(car, FUEL_PER_KM)
    tank = CARS[car].power_unit(ConditionParams()).max_fuel if car == NEXT else ConditionParams().max_fuel
    return min(per_km * laps * load_road(track, CARS[car]).track.length / 1000 + SPARE_KG, tank)
