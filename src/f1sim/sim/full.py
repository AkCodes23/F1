"""Every optional effect of the car, in the order they need (see each module): one list for the viewer, tests and checks."""
from __future__ import annotations

from f1sim.track.bumps import bump_places, bumps_at

from .airflow import Airflow
from .cooling import Cooling, CoolingParams
from .crash import CrashParams
from .damage import Damage, DamageParams
from .discs import DiscParams, Discs
from .drivetrain import Drivetrain
from .effects import Effect
from .engine_map import EngineMap
from .flat_spots import FlatSpotParams, FlatSpots
from .fuel_tank import FuelTank
from .garage import Garage
from .motor_2026 import Motor2026
from .power_unit import PowerUnit
from .pressure import Pressures
from .ride import Ride
from .runoff import RunOff
from .turbo import Turbo
from .tyres import CircuitTyres
from .weather import Sky, Weather
from .wheels import WheelParams, Wheels


# Share of the slipstream's drag saving that the brake ducts lose as air. A 2025 car keeps 0.65 of its downforce 10 m behind another
# [R, race/wake.py], so its nose meets air of 0.8 of the speed; that cools 0.84 as well, where 0.10 of the drag is saved (race/wake.py, TOW) [E]
BRAKE_WAKE = 1.5
# N on one wheel from which a strike wears out the suspension: a whole bevelled kerb of 5 cm at once (WheelParams.kerb_stiff). Cars are meant to
# drive over those, and in Jeddah the racing line does on every lap: with the 6000 N of DamageParams the front left broke after 11 to 22 laps.
# Sausage kerbs, 10 cm and more, still break it in a few strikes [E]
HARD_STRIKE_N = 12_500.0
NOSE_WORTH = 0.25   # share of the wing gone from which a planned stop changes it: 0.7 s a lap [M], so its 7 s pay after 10 laps
# What full_race.py adds for the corrected cars; the simulator that drivers are trained in has none of it (rl/racing_sim.py). Without
# `body_roll`: kerbs then cost the driver's lap of Spielberg 0.4 to 0.7 s [M], and no public data says that they should
IN_RACES = dict(split_yaw=True, dirty_air_heating=True, fuel_tank=True, sided_damage=True, dirty_air_brakes=True)


def all_effects(
    weather: Weather = Weather(),
    seed: int = 0,
    corrected: bool = False,
    split_yaw: bool = False,
    dirty_air_heating: bool = False,
    body_roll: bool = False,
    fuel_tank: bool = False,
    sided_damage: bool = False,
    lock_ups: bool = False,
    dirty_air_brakes: bool = False,
    rules_2026: bool = False,
) -> list[Effect]:
    """New effects for one BatchSim or Race with wearing=True. `corrected` adds the ones made for the corrected car
    (the circuit's 2025 tyres, engine power over rpm, engine braking, air in a slide, what lies beside the road, turbo, flat spots,
    single brake discs, bumps, thin air that cools less), which the trained drivers have never met.
    The others are off unless asked for; races ask for them (IN_RACES; `lock_ups` by Realism): `split_yaw`, `dirty_air_heating`, `body_roll` (a kerb lifts one side, body_roll.py),
    `fuel_tank` (fuel moves the weight, fuel_tank.py), `sided_damage` (a broken side pulls, damage.py), `lock_ups` (a pedal pressed
    too hard locks a wheel, for drivers with race/pedal_feel.py) and `dirty_air_brakes` (the wake brings the brake ducts less air).
    `rules_2026`, with `corrected`: for the car "f1-2026", whose motor and store are Motor2026; it has no turbo model yet."""
    newer = [Drivetrain(), Airflow(), RunOff(), *([] if rules_2026 else [Turbo()]), FlatSpots(FlatSpotParams(brake_locks=lock_ups)),
             Discs(DiscParams(dirty_air=BRAKE_WAKE if dirty_air_brakes else 0.0, thin_air=True))] if corrected else []
    tyres = [CircuitTyres(), EngineMap()] if corrected else []
    return [*tyres, Garage(), Sky(weather, seed=seed), PowerUnit(), *([Motor2026()] if rules_2026 else []),
            Cooling(CoolingParams(dirty_air_temp=35.0 if dirty_air_heating else 0.0, thin_air=corrected)), Pressures(),
            Wheels(WheelParams(split_yaw=split_yaw, body_roll=body_roll)),
            Damage(DamageParams(sided=sided_damage, **(dict(strike_from=HARD_STRIKE_N, nose_worth=NOSE_WORTH) if corrected else {})), seed=seed,
                   crash=CrashParams() if corrected else None), *newer, *([FuelTank()] if fuel_tank else []),
            Ride(**(dict(bumps=bumps_at, places=bump_places) if corrected else {}))]
