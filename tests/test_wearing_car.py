"""Tyres, brakes, fuel and ERS acting on the driven car (BatchSim with wearing=True)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.sim.telemetry import Telemetry, channels

CAR = CARS["f1-2025"]


def straight(**fit):
    sim = BatchSim(["Monza"], 1, CAR, plain=True, wearing=True)
    sim.free_drive = True
    sim.fit(0, **fit)
    sim.place(0, s=0)
    return sim


def time_to(sim, speed, pedal=1.0):
    while (sim.v[0] < speed) if pedal > 0 else (sim.v[0] > speed):
        sim.step(np.array([[0.0, pedal]]))
        assert sim.t[0] < 60
    return sim.t[0]


def test_nothing_changes_unless_asked_for():
    plain, wearing = BatchSim(["Monza"], 1, CAR), BatchSim(["Monza"], 1, CAR, wearing=True)
    assert plain.condition is None and wearing.condition is not None
    assert plain.observe().shape == wearing.observe().shape


def test_the_simple_car_cannot_wear():
    with pytest.raises(ValueError, match="dynamic"):
        BatchSim(["Monza"], 1, "f1", wearing=True)


def test_a_full_tank_makes_the_car_slower():
    assert time_to(straight(fuel=110, tyre_temp=100), 70) > 1.05 * time_to(straight(fuel=5, tyre_temp=100), 70)


def test_battery_power_helps_and_runs_out():
    full, empty = straight(fuel=10, charge=4e6), straight(fuel=10, charge=0)
    assert time_to(full, 75) < time_to(empty, 75) - 0.1
    while full.t[0] < 38:
        full.step(np.array([[0.0, 1.0]]))
    assert full.condition.state.deployed[0] > 3.9e6 and full.condition.outputs.ers_available[0] < 10e3


def test_cold_tyres_and_cold_brakes_cost_grip():
    stops = []
    for temp in (20, 100):
        sim = straight(tyre_temp=temp, fuel=10)
        sim.place(0, s=0, speed=60)
        stops.append(time_to(sim, 10, -1.0))
    assert stops[0] > 1.05 * stops[1]


def test_running_dry_stops_the_engine():
    sim = straight(fuel=0.5, charge=0)
    for _ in range(1500):
        sim.step(np.array([[0.0, 1.0]]))
    assert sim.condition.state.fuel[0] < 1e-3 and sim.v[0] < 60


def test_respawning_keeps_the_setup_but_renews_the_car():
    sim = straight(fuel=40, compound="soft")
    time_to(sim, 70)
    sim.place(0, s=0)
    assert sim.condition.state.fuel[0] == 40 and sim.condition.state.compound[0] == 0


@pytest.fixture(scope="module")
def stint():
    """Six laps of Spielberg near the limit on mediums."""
    sim = BatchSim(["Spielberg"], 1, CAR, wearing=True)
    sim.fit(0, fuel=60, compound="medium")
    sim.place(0, s=0)
    driver, log, laps = CentrelineDriver(sim), Telemetry(sim), []
    while sim.laps[0] < 6 and not sim.off[0] and sim.t[0] < 700:
        done = sim.laps[0]
        sim.step(driver.act())
        log.record()
        if sim.laps[0] > done:
            laps.append(float(sim.last_lap[0]))
    assert sim.laps[0] == 6, f"off at {sim.s[0]:.0f} m on lap {sim.laps[0]}"
    return sim, log.table(0), laps


def test_temperatures_settle_in_the_working_range(stint):
    _, log, _ = stint
    late = log["lap"] >= 4
    for axle in ("front", "rear"):
        assert 80 < log[f"axle_tyre_temp_{axle}"][late].mean() < 120
        assert log[f"axle_tyre_temp_{axle}"][late].max() < 160
        assert 250 < log[f"axle_brake_temp_{axle}"][late].mean() < 800
        assert log[f"axle_brake_temp_{axle}"][late].max() < 1150


def test_wear_fuel_and_energy_are_believable_over_a_stint(stint):
    sim, log, laps = stint
    state = sim.condition.state
    for wear in (state.wear_front[0], state.wear_rear[0]):
        assert 6 / 40 < wear < 6 / 15          # a medium lasts 15 to 40 laps
    assert 1.0 < (60 - state.fuel[0]) / 6 < 2.2  # kg a lap; real cars use about 1.5 here
    assert state.deployed[0] <= 4.0e6 and state.harvested[0] <= 2.0e6
    assert log["ers_deploy"].max() > 100 and log["ers_deploy"].min() < -50
    assert max(laps[1:]) - min(laps[1:]) < 1.5


def test_channels_with_wear_are_reported_only_when_it_is_simulated():
    with_wear = {c.name for c in channels(CAR, wearing=True) if c.modelled}
    without = {c.name for c in channels(CAR) if c.modelled}
    new = with_wear - without
    assert {"fuel_mass", "ers_charge", "ers_deploy", "axle_tyre_temp_front", "axle_brake_temp_rear", "axle_tyre_wear_rear"} <= new
