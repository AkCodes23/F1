"""Compiled race-condition update. Plain functions of one car; `step_all` loops over the active cars."""
from typing import NamedTuple

import numpy as np
from numba import njit

from .condition_params import MAX_WEAR


class State(NamedTuple):
    surface_front: np.ndarray  # C
    surface_rear: np.ndarray
    core_front: np.ndarray
    core_rear: np.ndarray
    wear_front: np.ndarray     # 0 new, 1 end of a normal stint
    wear_rear: np.ndarray
    grain_front: np.ndarray    # 0 clean, 1 surface fully torn
    grain_rear: np.ndarray
    compound: np.ndarray       # see condition_params: 0 soft ... 4 wet
    tyre_distance: np.ndarray  # m on this set
    tyre_laps: np.ndarray      # line crossings on this set
    disc_front: np.ndarray     # C
    disc_rear: np.ndarray
    fuel: np.ndarray           # kg
    charge: np.ndarray         # J in the store
    deployed: np.ndarray       # J taken from the store this lap
    harvested: np.ndarray      # J put into the store by the MGU-K this lap
    aged_front: np.ndarray     # 0 fresh rubber, 1 has lost 63% of what heat can take for good
    aged_rear: np.ndarray


class Inputs(NamedTuple):
    speed: np.ndarray
    friction_front: np.ndarray
    friction_rear: np.ndarray
    brake_front: np.ndarray
    brake_rear: np.ndarray
    engine: np.ndarray
    ers: np.ndarray
    wetness: np.ndarray        # 0 dry road, 1 thoroughly wet


class Outputs(NamedTuple):
    grip_front: np.ndarray       # multiplier
    grip_rear: np.ndarray
    brake_front: np.ndarray      # multiplier
    brake_rear: np.ndarray
    mass: np.ndarray             # kg
    engine_available: np.ndarray  # share of engine power the fuel still allows, 0..1
    fuel_flow: np.ndarray        # kg/h during the step
    ers_power: np.ndarray        # W at the MGU-K during the step, + deploy, - harvest
    ers_drive_power: np.ndarray  # W to add to the drivetrain (no brake harvest in it)
    ers_available: np.ndarray    # W that full deployment would give now
    mguh_power: np.ndarray       # W the MGU-H put into the store during the step
    mguh_direct_power: np.ndarray  # W the MGU-H fed straight to the MGU-K during the step, past the store


MAX_POWER = 1.0e7       # W, larger inputs are treated as this
MAX_SPEED = 150.0       # m/s
MAX_TYRE_TEMP = 400.0   # C, rubber is long destroyed
MAX_DISC_TEMP = 1600.0  # C
MAX_AGED = 50.0         # nothing is left to lose long before
KELVIN = 273.15

# No fastmath here: it would let the compiler drop the NaN checks in `clean`.
compiled = njit(cache=True, error_model="numpy")
# Functions that receive the array tuples are inlined: passing 30 arrays per car costs more than the physics.
inlined = njit(cache=True, error_model="numpy", inline="always")


@compiled
def clean(x, low, high):
    """Keep an input in range. NaN becomes 0."""
    if x != x:
        return 0.0
    return min(max(x, low), high)


@compiled
def s_curve(x):
    """0 far below, 0.5 at zero, 1 far above."""
    return 1.0 / (1.0 + np.exp(-x))


@compiled
def tyre_grip(surface, core, wear, grain, kind, axle, p):
    temp = p.surface_weight * surface + (1.0 - p.surface_weight) * core
    error = temp - p.ideal_temp[kind] - p.ideal_shift[axle]
    heat = p.temp_grip_floor + (1.0 - p.temp_grip_floor) / (1.0 + p.temp_sharpness * error * error)
    ratio = wear / p.cliff_wear
    ratio8 = ((ratio * ratio) ** 2) ** 2
    worn = 1.0 - p.wear_grip_loss * wear - p.cliff_grip_loss * ratio8 / (1.0 + ratio8)
    fresh = 1.0 + p.fresh_grip[kind] * np.exp(-wear / p.fresh_wear)
    return p.compound_grip[kind] * fresh * heat * worn * (1.0 - p.grain_grip_loss * grain)


@compiled
def brake_torque(temp, p):
    cold = p.cold_brake_loss * s_curve((p.cold_brake_temp - temp) / p.cold_brake_width)
    hot = p.hot_brake_loss * s_curve((temp - p.hot_brake_temp) / p.hot_brake_width)
    return 1.0 - cold - hot


@compiled
def flexing(speed, axle, p):
    """W that an axle's tyres make inside themselves by rolling."""
    return (p.flex_still[axle] + p.flex_air[axle] * speed * speed) * speed


@compiled
def heat_tyre(surface, core, friction, inside, airflow, wetness, axle, dt, p):
    """One implicit step of the two lumps, `friction` and `inside` in W. It is stable for any time step and any power."""
    link = p.surface_core_conductance[axle]
    air = p.tyre_still_cooling[axle] + p.tyre_air_cooling[axle] * airflow
    road = p.tyre_road_conductance[axle] * (1.0 + p.water_cooling * wetness)
    a = p.surface_heat_capacity[axle] / dt
    b = p.core_heat_capacity[axle] / dt
    surface_in = a * surface + p.tyre_heat_share * friction + air * p.air_temp + road * p.road_temp
    core_in = b * core + inside
    surface_sum = a + link + air + road
    core_sum = b + link
    det = surface_sum * core_sum - link * link
    new_surface = (surface_in * core_sum + link * core_in) / det
    new_core = (core_in * surface_sum + link * surface_in) / det
    return min(new_surface, MAX_TYRE_TEMP), min(new_core, MAX_TYRE_TEMP)


@compiled
def wear_tyre(wear, surface, friction, wetness, kind, axle, dt, p):
    """Wear follows friction energy, faster when the surface is too hot."""
    too_hot = s_curve((surface - p.ideal_temp[kind] - p.hot_wear_start) / p.hot_wear_width)
    added = p.wear_rate[kind] * friction * dt / p.wear_energy[axle] * (1.0 + p.hot_wear * too_hot)
    return min(wear + added * (1.0 - (1.0 - p.wet_wear_share) * wetness), MAX_WEAR)


@compiled
def grain_tyre(grain, core, friction, kind, axle, dt, p):
    """Sliding tears a cold tyre and rubs a warm one clean. Implicit step: stays between 0 and 1."""
    cold = s_curve((p.ideal_temp[kind] - p.grain_start - core) / p.grain_width)
    slid = friction * dt / p.wear_energy[axle]
    torn = p.grain_growth * p.grain_rate[kind] * cold * slid
    cleaned = p.grain_healing * (1.0 - cold) * slid
    return (grain + torn) / (1.0 + torn + cleaned)


@compiled
def age_tyre(aged, surface, core, kind, dt, p):
    """Heat changes the rubber for good, at a rate that doubles with every `ageing_doubling` degrees."""
    temp = p.surface_weight * surface + (1.0 - p.surface_weight) * core
    rate = p.ageing_rate[kind] * 2.0 ** ((temp - p.ideal_temp[kind]) / p.ageing_doubling)
    return min(aged + rate * dt, MAX_AGED)


@compiled
def aged_grip(aged, p):
    return 1.0 - p.ageing_grip_loss * (1.0 - np.exp(-aged))


@compiled
def heat_disc(temp, power, airflow, axle, dt, p):
    hot, cold = temp + KELVIN, p.air_temp + KELVIN
    radiation = p.disc_radiation[axle] * (hot * hot + cold * cold) * (hot + cold)
    cooling = p.disc_still_cooling[axle] + p.disc_air_cooling[axle] * airflow + radiation
    a = p.disc_heat_capacity[axle] / dt
    return min((a * temp + power + cooling * p.air_temp) / (a + cooling), MAX_DISC_TEMP)


@compiled
def deploy_power(room, request, p):
    """MGU-K drive power, fading out as the store or the lap allowance (room, J) runs out."""
    return request * p.mguk_power * min(1.0, room / p.ers_taper)


@compiled
def supply(room, request, turbine, p):
    """W of electricity for the MGU-K (from the MGU-H, from the store) where the MGU-H may feed it directly."""
    need = request * p.mguk_power / p.mguk_efficiency
    direct = min(need, turbine * p.mguh_direct)
    return direct, (need - direct) * min(1.0, room / p.ers_taper)


@inlined
def use_ers(c, request, engine, brake_rear, dt, s, o, p):
    """Move energy between store, MGU-K and MGU-H. Returns the power taken from the rear brakes."""
    charge, drive, harvest, from_brakes, fed = s.charge[c], 0.0, 0.0, 0.0, 0.0
    turbine = engine * p.mguh_power
    if request > 0.0:
        room = max(min(charge, p.deploy_limit - s.deployed[c]), 0.0)
        if p.mguh_direct > 0.0:
            direct, stored = supply(room, request, turbine, p)
            taken = min(stored * dt, room)
            drive = (direct + taken / dt) * p.mguk_efficiency
            turbine -= direct
            fed = direct
        else:
            drive = min(deploy_power(room, request, p), room * p.mguk_efficiency / dt)
            taken = drive / p.mguk_efficiency * dt
        charge -= taken
        s.deployed[c] += taken
    elif request < 0.0:
        room = max(min(p.store_capacity - charge, p.harvest_limit - s.harvested[c]), 0.0)
        wanted = min(-request * p.mguk_power * min(1.0, room / p.ers_taper), room / (p.mguk_efficiency * dt))
        harvest = min(wanted, brake_rear + engine * p.engine_power)
        from_brakes = min(harvest, brake_rear)
        stored = harvest * p.mguk_efficiency * dt
        charge += stored
        s.harvested[c] += stored
    room = max(p.store_capacity - charge, 0.0)
    mguh = min(turbine * min(1.0, room / p.ers_taper), room / dt)
    s.charge[c] = min(max(charge + mguh * dt, 0.0), p.store_capacity)
    o.mguh_power[c] = mguh
    o.mguh_direct_power[c] = fed
    o.ers_power[c] = drive - harvest
    o.ers_drive_power[c] = drive - (harvest - from_brakes)
    return from_brakes


@inlined
def burn_fuel(c, request, dt, s, o, p):
    """Returns the engine power fraction really delivered."""
    delivered = request * min(1.0, s.fuel[c] / p.fuel_taper)
    flow = min(delivered * p.max_fuel_flow, s.fuel[c] * 3600.0 / dt)
    s.fuel[c] = max(s.fuel[c] - flow * dt / 3600.0, 0.0)
    o.fuel_flow[c] = flow
    return delivered


@inlined
def refresh(c, s, o, table):
    """Work out the multipliers of car c from its state."""
    p = table[c]
    o.mass[c] = p.dry_mass + s.fuel[c]
    if p.neutral:
        o.grip_front[c] = o.grip_rear[c] = o.brake_front[c] = o.brake_rear[c] = 1.0
        o.engine_available[c] = 1.0
        o.ers_available[c] = 0.0
        return
    kind = s.compound[c]
    o.grip_front[c] = tyre_grip(s.surface_front[c], s.core_front[c], s.wear_front[c], s.grain_front[c], kind, 0, p)
    o.grip_rear[c] = tyre_grip(s.surface_rear[c], s.core_rear[c], s.wear_rear[c], s.grain_rear[c], kind, 1, p)
    if p.ageing_rate[kind] > 0.0:  # a factor of its own: sim/wheels.py compares two tyres with `tyre_grip`
        o.grip_front[c] *= aged_grip(s.aged_front[c], p)
        o.grip_rear[c] *= aged_grip(s.aged_rear[c], p)
    o.brake_front[c] = brake_torque(s.disc_front[c], p)
    o.brake_rear[c] = brake_torque(s.disc_rear[c], p)
    o.engine_available[c] = min(1.0, s.fuel[c] / p.fuel_taper)
    room = max(min(s.charge[c], p.deploy_limit - s.deployed[c]), 0.0)
    if p.mguh_direct > 0.0:
        direct, stored = supply(room, 1.0, o.engine_available[c] * p.mguh_power, p)
        o.ers_available[c] = (direct + stored) * p.mguk_efficiency
    else:
        o.ers_available[c] = deploy_power(room, 1.0, p)


@inlined
def step_car(c, dt, i, crossed, s, o, p):
    speed = clean(i.speed[c], 0.0, MAX_SPEED)
    slide_front = clean(i.friction_front[c], 0.0, MAX_POWER)
    slide_rear = clean(i.friction_rear[c], 0.0, MAX_POWER)
    brake_front = clean(i.brake_front[c], 0.0, MAX_POWER)
    brake_rear = clean(i.brake_rear[c], 0.0, MAX_POWER)
    wetness = clean(i.wetness[c], 0.0, 1.0)
    airflow = speed ** 0.8  # turbulent flow over a flat plate
    kind = s.compound[c]
    if crossed:
        s.deployed[c] = s.harvested[c] = 0.0
        s.tyre_laps[c] += 1.0
    s.tyre_distance[c] += speed * dt

    engine = burn_fuel(c, clean(i.engine[c], 0.0, 1.0), dt, s, o, p)
    brake_rear -= use_ers(c, clean(i.ers[c], -1.0, 1.0), engine, brake_rear, dt, s, o, p)

    s.wear_front[c] = wear_tyre(s.wear_front[c], s.surface_front[c], slide_front, wetness, kind, 0, dt, p)
    s.wear_rear[c] = wear_tyre(s.wear_rear[c], s.surface_rear[c], slide_rear, wetness, kind, 1, dt, p)
    if p.grain_growth > 0.0:
        s.grain_front[c] = grain_tyre(s.grain_front[c], s.core_front[c], slide_front, kind, 0, dt, p)
        s.grain_rear[c] = grain_tyre(s.grain_rear[c], s.core_rear[c], slide_rear, kind, 1, dt, p)
    if p.ageing_rate[kind] > 0.0:
        s.aged_front[c] = age_tyre(s.aged_front[c], s.surface_front[c], s.core_front[c], kind, dt, p)
        s.aged_rear[c] = age_tyre(s.aged_rear[c], s.surface_rear[c], s.core_rear[c], kind, dt, p)
    s.surface_front[c], s.core_front[c] = heat_tyre(
        s.surface_front[c], s.core_front[c], slide_front, flexing(speed, 0, p), airflow, wetness, 0, dt, p)
    s.surface_rear[c], s.core_rear[c] = heat_tyre(
        s.surface_rear[c], s.core_rear[c], slide_rear, flexing(speed, 1, p), airflow, wetness, 1, dt, p)
    s.disc_front[c] = heat_disc(s.disc_front[c], brake_front, airflow, 0, dt, p)
    s.disc_rear[c] = heat_disc(s.disc_rear[c], brake_rear, airflow, 1, dt, p)


@compiled
def step_all(dt, inputs, crossed, active, s, o, table):
    for c in range(len(active)):
        if not active[c]:
            continue
        if not table[c].neutral:
            step_car(c, dt, inputs, crossed[c], s, o, table[c])
        refresh(c, s, o, table)
