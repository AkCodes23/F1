"""Race-distance effects: tyres, brakes, fuel and ERS."""
import time
from dataclasses import replace

import numpy as np
import pytest

from condition_lap import DT, LAP_CSV, spielberg_lap
from f1sim.car.condition import HARD, MEDIUM, SOFT, Condition, ConditionParams

P = ConditionParams()
if not LAP_CSV.exists():
    pytest.skip("the real Spielberg lap is not on this computer (tools/fetch_real_laps.py)", allow_module_level=True)
LAP = spielberg_lap()
# Seconds per lap for losing all grip, from car.params.speed_profile on Spielberg with the "f1" car:
# 2% less grip costs 0.69 s, 5% costs 1.79 s, 10% costs 3.8 s.
SECONDS_PER_GRIP = 36.0
IDLE = dict(speed=0, friction_front=0, friction_rear=0, brake_front=0, brake_rear=0, engine=0, ers=0)


def drive_laps(cond, laps, each_step=None):
    """Repeat the recorded lap. Returns mean grip of both axles per lap, shape (laps, cars)."""
    grip = np.zeros((laps, cond.n_cars))
    steps = len(LAP.speed)
    for lap in range(laps):
        for i in range(steps):
            out = cond.step(DT, *(channel[i] for channel in LAP), crossed_line=i == 0)
            grip[lap] += 0.5 * (out.grip_front + out.grip_rear) / steps
            if each_step:
                each_step(lap)
    return grip


def copy_all(cond):
    return [a.copy() for a in (*cond.state, *cond.outputs)]


# --- starting values ---------------------------------------------------------------------------

def test_fresh_medium_at_ideal_temperature_has_exactly_the_reference_grip():
    cond = Condition(1)
    cond.reset(0, tyre_temp=P.ideal_temp[MEDIUM], fuel=50)
    assert cond.outputs.grip_front[0] == cond.outputs.grip_rear[0] == 1.0
    assert cond.outputs.mass[0] == 798 + 50


def test_grip_is_within_3_percent_inside_the_30_degree_window():
    cond = Condition(2)
    cond.reset(0, tyre_temp=85)
    cond.reset(1, tyre_temp=115)
    np.testing.assert_allclose(cond.outputs.grip_front, 0.97, atol=0.002)


def test_soft_grips_best_and_hard_least_at_their_own_ideal_temperature():
    cond = Condition(3)
    for kind in (SOFT, MEDIUM, HARD):
        cond.reset(kind, compound=kind, tyre_temp=P.ideal_temp[kind])
    soft, medium, hard = cond.outputs.grip_rear
    assert 1.03 > soft > medium > hard > 0.97


@pytest.mark.parametrize("temp", [20, 70, 160])
def test_tyres_outside_their_window_are_weaker(temp):
    cond = Condition(1)
    cond.reset(0, tyre_temp=temp)
    assert 0.6 < cond.outputs.grip_front[0] < 0.95


def test_brakes_work_from_350_to_1000_and_are_weak_outside():
    cond = Condition(5)
    for car, temp in enumerate((50, 350, 650, 1000, 1300)):
        cond.reset(car, brake_temp=temp)
    cold, low, middle, high, hot = cond.outputs.brake_front
    assert cold < 0.6 and hot < 0.75
    assert low > 0.95 and high > 0.95 and middle > 0.999


# --- conservation ------------------------------------------------------------------------------

def test_fuel_used_equals_flow_times_time_until_the_tank_is_empty():
    cond = Condition(1)
    cond.reset(0, fuel=0.5)
    rng, used = np.random.default_rng(0), 0.0
    for _ in range(1500):
        out = cond.step(DT, **{**IDLE, "engine": rng.uniform(0.5, 1)})
        assert 0 <= out.fuel_flow[0] <= 100
        used += out.fuel_flow[0] * DT / 3600
        assert out.mass[0] == 798 + cond.state.fuel[0]
    assert used == pytest.approx(0.5, abs=1e-6)
    assert 0 <= cond.state.fuel[0] < 1e-6
    assert out.engine_available[0] < 1e-3  # no fuel, no power


def test_full_throttle_burns_100_kg_per_hour():
    cond = Condition(1)
    for _ in range(round(36 / DT)):
        out = cond.step(DT, **{**IDLE, "engine": 1})
    assert out.fuel_flow[0] == 100
    assert cond.state.fuel[0] == pytest.approx(109.0)


def test_store_energy_balances_every_step():
    cond = Condition(8)
    cond.reset(slice(None), charge=2e6)
    rng = np.random.default_rng(1)
    for step in range(4000):
        before = cond.state.charge.copy()
        out = cond.step(DT, 60, 2e4, 4e4, 5e4, rng.uniform(0, 4e5, 8), rng.uniform(0, 1, 8),
                        rng.uniform(-1, 1, 8), crossed_line=step % 1280 == 0)
        into = np.maximum(-out.ers_power, 0) * P.mguk_efficiency + out.mguh_power
        taken = np.maximum(out.ers_power, 0) / P.mguk_efficiency
        np.testing.assert_allclose(cond.state.charge - before, (into - taken) * DT, atol=1e-6)
        assert np.all((cond.state.charge >= 0) & (cond.state.charge <= P.store_capacity))
        assert np.all(np.abs(out.ers_power) <= 120e3)
    assert cond.state.deployed.min() > 0 and cond.state.harvested.min() > 0


def test_per_lap_deployment_limit_and_reset_at_the_line():
    big_store = replace(P, store_capacity=2e7)  # so the lap limit bites, not the store
    cond = Condition(1, big_store)
    deployed = 0.0
    for _ in range(2000):
        out = cond.step(DT, **{**IDLE, "speed": 60, "ers": 1})
        deployed += out.ers_power[0] / P.mguk_efficiency * DT
    assert deployed == pytest.approx(4e6, rel=1e-3) and deployed <= 4e6 + 1e-3
    assert out.ers_available[0] < 100
    out = cond.step(DT, **{**IDLE, "speed": 60, "ers": 1}, crossed_line=True)
    assert out.ers_power[0] == 120e3


def test_per_lap_harvest_limit():
    cond = Condition(1, replace(P, store_capacity=2e7))
    cond.reset(0, charge=0)
    for _ in range(2000):
        out = cond.step(DT, **{**IDLE, "speed": 60, "brake_rear": 5e5, "ers": -1})
    harvested = cond.state.harvested[0]
    assert harvested == pytest.approx(2e6, rel=1e-3) and harvested <= 2e6
    assert cond.state.charge[0] == pytest.approx(harvested)
    assert out.ers_power[0] > -100


def test_empty_store_gives_no_power_and_full_store_takes_none():
    cond = Condition(2)
    cond.reset(0, charge=0)
    out = cond.step(DT, 60, 0, 0, 0, 5e5, 0, np.array([1, -1]))
    np.testing.assert_array_equal(out.ers_power, 0)
    np.testing.assert_array_equal(cond.state.charge, [0, P.store_capacity])


def test_harvest_cannot_exceed_the_power_that_is_there():
    cond = Condition(3)
    cond.reset(slice(None), charge=1e6)
    out = cond.step(DT, 60, 0, 0, 0, np.array([0, 5e4, 5e5]), 0, -1)
    np.testing.assert_allclose(out.ers_power, [0, -5e4, -120e3])
    np.testing.assert_array_equal(out.ers_drive_power, 0)  # all of it came out of the brake demand
    out = cond.step(DT, 60, 0, 0, 0, 0, 1, -1)
    np.testing.assert_allclose(out.ers_drive_power, -120e3)  # here the engine pays for it


def test_harvesting_keeps_the_rear_discs_cooler():
    cond = Condition(2)
    cond.reset(slice(None), charge=1e6)
    for _ in range(40):
        cond.step(DT, 60, 0, 0, 5e5, 4e5, 0, np.array([0, -1]))
    assert cond.state.disc_rear[1] < cond.state.disc_rear[0] - 50
    assert cond.state.disc_front[1] == cond.state.disc_front[0]


# --- a real lap --------------------------------------------------------------------------------

def test_spielberg_temperatures_settle_in_the_working_ranges():
    cond = Condition(1)
    tyres, discs = [], []

    def note(lap):
        if lap >= 10:
            s = cond.state
            tyres.append([s.surface_front[0], s.surface_rear[0], s.core_front[0], s.core_rear[0]])
            discs.append([s.disc_front[0], s.disc_rear[0]])

    drive_laps(cond, 14, note)
    tyres, discs = np.array(tyres), np.array(discs)
    print("\ntyre mean, min, max", tyres.mean(0), tyres.min(0), tyres.max(0))
    print("disc mean, min, max", discs.mean(0), discs.min(0), discs.max(0))
    assert np.all((tyres.mean(0) > 88) & (tyres.mean(0) < 115))
    assert np.all(np.ptp(tyres[:, 2:], axis=0) < 10)  # the core is steady
    assert np.all(np.ptp(tyres[:, :2], axis=0) > 15)  # the surface swings
    assert tyres.max() < 170
    assert np.all((discs.mean(0) > 400) & (discs.mean(0) < 750))
    assert discs.min() > 250 and discs.max() < 1200


def test_race_fuel_lasts_a_spielberg_race():
    cond = Condition(1)
    drive_laps(cond, 2)
    per_lap = (110 - cond.state.fuel[0]) / 2
    assert 85 < per_lap * 71 < 110


def test_compounds_wear_in_order_with_realistic_stints_and_lap_time_loss():
    laps = 45
    cond = Condition(6)
    cond.set_params(slice(3, 6), replace(P, wear_energy=(1e20, 1e20)))  # the same tyres, but they never wear
    for car in range(6):
        cond.reset(car, compound=car % 3)
    wear = []
    grip = drive_laps(cond, laps, lambda lap: wear.append(np.maximum(cond.state.wear_front, cond.state.wear_rear)))
    wear = np.array(wear).reshape(laps, -1, 6)[:, -1, :3]
    stint = 1 + np.argmax(wear >= 1, axis=0)
    worn_off = grip[:, 3:] - grip[:, :3]  # grip lost to wear alone, without warm-up
    loss = np.array([worn_off[stint[k] - 1, k] * SECONDS_PER_GRIP / stint[k] for k in range(3)])
    print("\nstint laps", stint, "seconds lost per lap", loss.round(3))
    print("grip on laps 1, 2, 4, 10\n", grip[[0, 1, 3, 9], :3].round(3))
    assert np.all(wear[-1] >= 1)
    assert 12 <= stint[SOFT] <= 18 and 21 <= stint[MEDIUM] <= 29 and 34 <= stint[HARD] <= 45
    assert 0.12 >= loss[SOFT] > loss[MEDIUM] > loss[HARD] >= 0.03
    for k in range(3):  # wear wins over warm-up: the worn tyre is slower than it was when warm
        assert grip[stint[k] - 1, k] < grip[4, k]
    # Past the stint the tyre falls off faster than before.
    assert worn_off[24, SOFT] - worn_off[14, SOFT] > worn_off[14, SOFT] - worn_off[4, SOFT]
    np.testing.assert_allclose(cond.state.tyre_laps, laps)
    np.testing.assert_allclose(cond.state.tyre_distance, laps * 4318, rtol=0.01)


def test_overheated_tyres_wear_faster():
    cond = Condition(2)
    cond.reset(0, tyre_temp=100)
    cond.reset(1, tyre_temp=160)
    cond.step(DT, 60, 5e4, 5e4, 0, 0, 1, 0)
    assert cond.state.wear_rear[1] > 2 * cond.state.wear_rear[0] > 0


# --- safety ------------------------------------------------------------------------------------

def test_any_input_keeps_every_number_finite_and_not_negative():
    values = np.array([0, -1, 1e-300, 1, 1e3, 1e9, 1e300, np.inf, -np.inf, np.nan])
    rng = np.random.default_rng(2)
    cond = Condition(64)
    cond.reset(slice(0, 32), fuel=0, charge=0, tyre_temp=0, brake_temp=0)
    for _ in range(600):
        cond.step(10 ** rng.uniform(-6, 2), *rng.choice(values, (7, 64)), crossed_line=rng.random(64) < 0.1)
        for name, a in (*cond.state._asdict().items(), *cond.outputs._asdict().items()):
            assert np.all(np.isfinite(a)), name
            if name not in ("ers_power", "ers_drive_power"):
                assert np.all(a >= 0), name
        for a in cond.outputs[:4]:
            assert np.all((a > 0) & (a < 1.05))


def test_a_huge_power_spike_does_not_make_temperatures_oscillate():
    cond = Condition(1)
    cond.step(DT, 60, 1e9, 1e9, 1e9, 1e9, 1, 0)
    last = cond.state.surface_front[0]
    assert last > 100
    for _ in range(200):
        cond.step(DT, **{**IDLE, "speed": 60})
        assert cond.state.surface_front[0] < last
        last = cond.state.surface_front[0]


def test_temperatures_never_cool_below_the_surroundings():
    cond = Condition(1)
    for _ in range(2000):
        cond.step(60.0, **{**IDLE, "speed": 80})
    s = cond.state
    assert 25 <= s.surface_front[0] <= 40 and 25 <= s.core_rear[0] <= 40
    assert s.disc_front[0] == pytest.approx(25, abs=0.1)


def test_grip_changes_smoothly_with_temperature():
    cond = Condition(400)
    for car, temp in enumerate(np.linspace(0, 250, 400)):
        cond.reset(car, tyre_temp=temp, brake_temp=temp * 5)
    for a in (cond.outputs.grip_front, cond.outputs.brake_front):
        assert 0 < np.abs(np.diff(a)).max() < 0.02
        assert np.abs(np.diff(a, 2)).max() < 0.002  # no kinks


def test_inactive_cars_do_not_change():
    cond = Condition(3)
    before = copy_all(cond)
    cond.step(DT, 60, 5e4, 5e4, 2e5, 2e5, 1, 1, crossed_line=True, active=np.array([True, False, True]))
    for old, new in zip(before, copy_all(cond)):
        assert new[1] == old[1]
    assert cond.state.fuel[0] < 110 and cond.state.fuel[2] < 110


def test_the_same_inputs_give_the_same_answers():
    a, b = Condition(2), Condition(2)
    drive_laps(a, 1)
    drive_laps(b, 1)
    for x, y in zip(copy_all(a), copy_all(b)):
        np.testing.assert_array_equal(x, y)
    assert a.state.fuel[0] < 110


def test_neutral_mode_changes_nothing():
    cond = Condition(2, ConditionParams(neutral=True))
    cond.reset(0, fuel=40, compound="soft", tyre_temp=0, brake_temp=0)
    state = [a.copy() for a in cond.state]
    for _ in range(50):
        out = cond.step(DT, 80, 1e6, 1e6, 1e6, 1e6, 0.7, 1, crossed_line=True)
        for a in out[:4]:
            np.testing.assert_array_equal(a, 1.0)
        np.testing.assert_array_equal(out.mass, [838, 908])
        np.testing.assert_array_equal(out.engine_available, 1.0)
        np.testing.assert_array_equal(out.ers_power, 0)
    for old, new in zip(state, cond.state):
        np.testing.assert_array_equal(old, new)


# --- reset, pit stops, parameters --------------------------------------------------------------

def test_pit_stop_fits_new_tyres_only_to_that_car():
    cond = Condition(2)
    drive_laps(cond, 2)
    other = [a[1] for a in copy_all(cond)]
    s = cond.state
    kept = (s.fuel[0], s.charge[0], s.disc_front[0])
    cond.pit_stop(0, "hard")
    assert (s.compound[0], s.wear_front[0], s.wear_rear[0], s.tyre_laps[0], s.tyre_distance[0]) == (HARD, 0, 0, 0, 0)
    assert s.surface_rear[0] == s.core_front[0] == 70
    assert (s.fuel[0], s.charge[0], s.disc_front[0]) == kept and kept[0] < 110
    assert cond.outputs.grip_front[0] < 0.95  # cold new tyres
    assert other == [a[1] for a in copy_all(cond)]


@pytest.mark.parametrize("bad", [dict(fuel=-1), dict(fuel=111), dict(fuel=np.nan), dict(compound="ultra"),
                                 dict(compound=5), dict(charge=5e6), dict(tyre_temp=np.inf), dict(brake_temp=1e4)])
def test_reset_refuses_impossible_values(bad):
    with pytest.raises(ValueError):
        Condition(1).reset(0, **bad)


def test_step_refuses_a_bad_time_step():
    for dt in (0, -1, np.nan):
        with pytest.raises(ValueError):
            Condition(1).step(dt, **IDLE)


@pytest.mark.parametrize("bad", [dict(ers_taper=0), dict(ideal_temp=(1, 2)), dict(air_temp=np.nan),
                                 dict(dry_mass=-1), dict(tyre_heat_share=1.2), dict(cold_brake_loss=0.8)])
def test_parameters_are_checked(bad):
    with pytest.raises(ValueError):
        ConditionParams(**bad)


def test_cars_can_have_their_own_parameters():
    cond = Condition(2)
    cond.set_params(1, replace(P, max_fuel_flow=50.0))
    cond.reset(1)
    out = cond.step(DT, **{**IDLE, "engine": 1})
    np.testing.assert_array_equal(out.fuel_flow, [100, 50])


# --- speed -------------------------------------------------------------------------------------

def test_at_least_two_million_car_updates_per_second():
    cars, steps = 4096, 100
    cond = Condition(cars)
    rng = np.random.default_rng(3)
    inputs = [np.resize(channel, cars) for channel in LAP]
    order = rng.permutation(cars)  # neighbours are at different points of the lap
    inputs = [channel[order] for channel in inputs]
    cond.step(DT, *inputs)  # compile
    best = np.inf
    for _ in range(7):  # best of several: other programs may be using the machine
        start = time.perf_counter()
        for _ in range(steps):
            cond.step(DT, *inputs)
        best = min(best, time.perf_counter() - start)
    assert cond.state.fuel.min() < 110
    rate = cars * steps / best
    print(f"\n{rate / 1e6:.1f} million car-updates per second")
    assert rate > 2e6
