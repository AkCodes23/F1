"""The car of 2026: what the rules say, the energy books, and a whole lap with the rule driver."""
import numpy as np
import pytest

from f1sim.car.condition_params import ConditionParams
from f1sim.car.params import CARS, speed_profile
from f1sim.car.race_car import race_car
from f1sim.car.rules_2026 import CLIP_S, STORE_J, Car2026, electric_limit, straight_zones
from f1sim.race.full_race import full_race
from f1sim.race.models import ModelDrivers
from f1sim.race.red_flag import race_control
from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.full import all_effects
from f1sim.sim.motor_2026 import Motor2026, ideal_lap
from f1sim.track.road import load_road

NEW, OLD = CARS["f1-2026"], CARS["f1-2025-calibrated"]


@pytest.mark.parametrize("kmh, usual, override", [(100, 350, 350), (290, 350, 350), (320, 200, 350), (340, 100, 300), (345, 0, 200), (355, 0, 0), (380, 0, 0)])
def test_the_motor_fades_with_speed_as_the_rules_say(kmh, usual, override):
    assert electric_limit(kmh / 3.6) == pytest.approx(1e3 * usual, abs=1)
    assert electric_limit(kmh / 3.6, True) == pytest.approx(1e3 * override, abs=1)


def test_smaller_lighter_and_with_less_air():
    assert (NEW.wheelbase, NEW.width) == (3.4, 1.9) and NEW.mass == OLD.mass - 32
    assert NEW.lift_area == pytest.approx(0.70 * OLD.lift_area)
    assert NEW.drag_area * NEW.drs_drag == pytest.approx(0.45 * OLD.drag_area)
    assert NEW.mu_front < OLD.mu_front and NEW.mu_rear < OLD.mu_rear     # narrower tyres, the same rubber
    front = 1 - NEW.cg_to_front / NEW.wheelbase
    assert 0.44 <= front <= 0.46                                          # rules: at least 44% in front and 54% behind


def test_no_turbine_and_a_store_of_4_mj():
    p = NEW.power_unit(ConditionParams())
    assert p.mguh_power == p.mguh_direct == 0 and p.mguk_power == 350e3 and p.store_capacity == 4e6
    assert 0.6 < p.engine_power / (p.engine_power + p.mguk_power) * 1.1 < 0.65   # about half and half


def test_wings_open_only_on_long_straights():
    track = load_road("Spielberg", NEW).track
    speed = speed_profile(track, NEW)[0]
    zones = straight_zones(track, NEW, speed)
    assert 0.2 < zones.mean() < 0.8
    assert np.quantile(speed[zones] ** 2 * np.abs(track.curvature[zones]), 0.90) < 15
    assert np.count_nonzero(np.diff(zones.astype(int)) == 1) <= 5


def test_an_ideal_lap_spends_no_more_than_it_has():
    track = load_road("Spielberg", NEW).track
    p = NEW.power_unit(ConditionParams())
    zones = straight_zones(track, NEW, speed_profile(track, NEW)[0])
    v, steady, motor, (_, clip, income) = ideal_lap(track, NEW, p, zones)
    dt = np.append(np.diff(track.s), track.length - track.s[-1]) / v
    assert (dt * electric_limit(v) * (motor > 0)).sum() / p.mguk_efficiency <= 1.05 * income
    assert income <= p.harvest_limit and dt[clip].sum() < 1.1 * CLIP_S
    assert ideal_lap(track, NEW, p, zones, start_j=STORE_J)[1] < steady - 0.3
    assert steady < speed_profile(track, NEW, zones, None, np.zeros(len(v)))[2]


def drive(laps=2, override=False):
    effects = all_effects(corrected=True, rules_2026=True)
    motor = next(e for e in effects if isinstance(e, Motor2026))
    sim = BatchSim(["Spielberg"], 1, race_car("f1-2026", "Spielberg"), wearing=True, effects=effects)
    motor.override[:] = override
    driver, rows = ExpertDriver(sim, margin=0.85), []
    while sim.laps[0] < laps and not sim.off[0] and sim.t[0] < 90 * laps:
        sim.step(driver.act())
        state = sim.condition.state
        rows.append((sim.v[0], motor.motor_w[0], motor.clip_w[0] + motor.spare_w[0], state.charge[0], state.harvested[0], sim.drs[0]))
    return sim, np.array(rows).T


def test_drives_whole_laps_within_the_rules():
    sim, (v, motor, clip, charge, back, wings) = drive()
    assert sim.laps[0] == 2 and not sim.off[0]
    assert 66 < sim.last_lap[0] < 82                                      # pole 66.1; at 85% of the grip that he has practised with
    assert (motor <= electric_limit(v) + 6e3).all()                      # the speed is one step younger than the power
    assert motor.max() > 340e3 and clip.max() > 100e3 and wings.any()
    assert charge.min() >= 0 and charge.max() <= 4e6 + 2e4 and back.max() <= 7e6 + 2e4


def test_drives_a_lap_without_wear_too():
    sim = BatchSim(["Spielberg"], 1, "f1-2026")
    driver = ExpertDriver(sim)
    while sim.laps[0] < 1 and not sim.off[0] and sim.t[0] < 100:
        sim.step(driver.act())
    assert sim.laps[0] == 1


def test_only_for_its_own_car():
    assert isinstance(NEW, Car2026) and not isinstance(OLD, Car2026)
    with pytest.raises(ValueError, match="f1-2026"):
        BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=[Motor2026()])


def test_what_the_motor_brakes_does_not_wait_for_warm_discs():
    """The motor leaves the rear discs cold. Counted as weak brakes, that sent the car into every slow corner on its front tyres alone."""
    effects = all_effects(corrected=True, rules_2026=True)
    sim = BatchSim(["Spielberg"], 2, race_car("f1-2026", "Spielberg"), wearing=True, effects=effects)
    state, bites = sim.condition.state, []
    for full in (False, True):
        for c in range(2):
            sim.place(c, 100.0, 0.0, 30.0, 0.0)
        state.disc_rear[:], state.charge[:] = 60.0, 4e6 if full else 1e6
        sim.step(np.tile([0.0, -0.3], (2, 1)))
        bites.append(sim.condition.outputs.brake_rear[0])
    assert bites[0] > 0.98 > 0.9 > bites[1]      # a full store cannot take anything: then the discs do it all


def test_a_field_races_and_uses_its_batteries():
    race = full_race("Spielberg", 6, 4, "f1-2026", seed=1)
    control = race_control(race)
    drivers, store, laps = ModelDrivers(race, control, [None] * 6, fast=True), [], []
    while not race.finished and race.t < 500:
        race.step(drivers.act())
        control.update()
        store.append(race.sim.condition.state.charge / STORE_J)
        laps.append(race.laps_done.copy())
    store, laps = np.array(store), np.array(laps)
    assert np.isfinite(race.finish_time).sum() >= 5
    assert np.nanmin(race.best_lap) < 74
    assert 0.2 < store[laps >= 1].mean() < 0.7
