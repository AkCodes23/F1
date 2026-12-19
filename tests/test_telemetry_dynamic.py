"""Telemetry of the dynamic car must agree with its physics, and still admit what is missing."""
import numpy as np
import pytest

from f1sim.car.dynamic import GRAVITY
from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.sim.telemetry import Telemetry, channels

CAR = CARS["f1-2025"]


@pytest.fixture(scope="module")
def log():
    sim = BatchSim(["Monza"], 1, CAR, plain=True)
    sim._drs[0] = np.arange(sim._drs.shape[1]) < 250  # the flap may open on the first 500 m
    driver, telemetry = CentrelineDriver(sim), Telemetry(sim)
    while sim.laps[0] < 1 and sim.t[0] < 200:
        sim.step(driver.act())
        telemetry.record()
    assert sim.laps[0] == 1
    return telemetry.table(0)


def names(car, modelled):
    return {ch.name for ch in channels(car) if ch.modelled == modelled}


def test_gearbox_and_drs_are_reported(log):
    assert set(np.unique(log["gear"])) <= set(range(1, 9)) and log["gear"].max() == 8
    assert 4000 <= log["rpm"].min() and log["rpm"].max() < 13000
    assert log["drs"].max() == 1 and log["drs"][(log["distance"] > 900) & (log["distance"] < 3000)].max() == 0


def test_axle_loads_add_up_to_weight_plus_downforce(log):
    total = log["axle_load_front"] + log["axle_load_rear"]
    assert total == pytest.approx(CAR.mass * GRAVITY / 1000 + log["downforce"], abs=0.1)  # Monza without its hills


def test_downforce_and_drag_grow_with_the_square_of_speed(log):
    fast, shut = log["speed"] > 250, log["drs"] == 0
    for name in ("downforce", "drag"):
        ratio = (log[name] / log["speed"] ** 2)[fast & shut]
        assert ratio.max() / ratio.min() < 1.05


def test_brakes_take_the_energy_out_of_the_car(log):
    """Braking power is close to mass x deceleration x speed, less what drag and tyres do."""
    hard = log["brake"] > 80
    assert hard.any()
    needed = -CAR.mass * log["long_g"] * GRAVITY * log["speed"] / 3.6 / 1000
    brakes = log["brake_power_front"] + log["brake_power_rear"]
    assert np.median(brakes[hard] / needed[hard]) == pytest.approx(0.95, abs=0.2)


def test_engine_power_never_exceeds_the_limit(log):
    assert 0.98 * CAR.power / 1000 < log["engine_power"].max() <= CAR.power / 1000 + 1


def test_axle_channels_do_not_pretend_to_be_per_wheel():
    lacking = names(CAR, modelled=False)
    assert {"tyre_slip_fl", "tyre_temp_fl", "brake_temp_rr", "fuel_mass", "ers_charge"} <= lacking
    assert {"axle_slip_front", "axle_load_rear", "gear", "rpm", "drs", "downforce"} <= names(CAR, modelled=True)


def test_simple_car_still_says_what_it_lacks():
    assert {"gear", "rpm", "drs", "downforce", "axle_load_front"} <= names(CARS["f1"], modelled=False)
    assert "steer_demand" in names(CARS["f1"], modelled=True)


def test_every_channel_name_is_unique_for_both_cars():
    for car in (CARS["f1"], CAR):
        listed = [ch.name for ch in channels(car)]
        assert len(listed) == len(set(listed))
