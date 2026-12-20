"""The MGU-H may feed the motor directly, outside the 4 MJ a lap from the battery; only the corrected car does it."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.condition import Condition, ConditionParams
from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim, cached_profile
from f1sim.sim.energy_plan import lap_plan
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.wearing import DRIVELINE, matched_engine
from f1sim.track.road import load_road

CORRECTED, OLD = CARS["f1-2025-calibrated"], CARS["f1-2025"]
DT = 0.05


def flat_out(params, seconds, **start):
    """Condition after `seconds` of full throttle, and the J that the motor gave."""
    cars, given = Condition(1, params), 0.0
    cars.reset(0, **start)
    for _ in range(round(seconds / DT)):
        given += cars.step(DT, 70.0, 0, 0, 0, 0, 1.0, 1.0).ers_drive_power[0] * DT
    return cars, given


def test_the_old_car_keeps_its_engine_and_its_battery_rules():
    assert matched_engine(OLD) == ConditionParams() and ConditionParams().mguh_direct == 0


def test_the_corrected_engine_and_motor_give_the_measured_power_together():
    p = matched_engine(CORRECTED)
    assert p.engine_power < 620e3 and p.mguh_direct == 1
    assert DRIVELINE * p.engine_power < CORRECTED.power < DRIVELINE * (p.engine_power + p.mguk_power)


def test_energy_straight_from_the_turbine_does_not_count_against_the_lap():
    params = replace(ConditionParams(), mguh_power=75e3, mguh_direct=1.0)
    cars, _ = flat_out(params, 10)
    from_battery = params.mguk_power / params.mguk_efficiency - params.mguh_power
    assert cars.state.deployed[0] == pytest.approx(10 * from_battery, rel=1e-6)


def test_energy_is_neither_made_nor_lost():
    params = replace(ConditionParams(), mguh_power=75e3, mguh_direct=1.0)
    cars, given = flat_out(params, 60, charge=2e6)
    income = 75e3 * 60
    assert given / params.mguk_efficiency == pytest.approx(2e6 - cars.state.charge[0] + income, rel=1e-6)


def test_an_empty_battery_leaves_the_turbines_share():
    params = replace(ConditionParams(), mguh_power=75e3, mguh_direct=1.0)
    cars, _ = flat_out(params, 5, charge=0.0)
    assert cars.outputs.ers_available[0] == pytest.approx(75e3 * params.mguk_efficiency, rel=1e-6)
    assert cars.outputs.ers_drive_power[0] == pytest.approx(75e3 * params.mguk_efficiency, rel=1e-6)


def test_without_the_turbine_the_motor_stops_with_the_battery():
    cars, _ = flat_out(ConditionParams(mguh_power=0.0, mguh_direct=1.0), 5, charge=0.0)
    assert cars.outputs.ers_drive_power[0] == 0


def test_the_plan_lets_the_motor_help_longer_for_the_same_battery():
    track, speed = load_road("Monza", CORRECTED).track, cached_profile("Monza", CORRECTED)
    p = matched_engine(CORRECTED)
    direct, stored = (lap_plan(track, CORRECTED, speed, replace(p, mguh_direct=d)) for d in (1.0, 0.0))
    assert direct.income <= p.deploy_limit
    assert (direct.cost <= direct.income).sum() > (stored.cost <= stored.income).sum()


def test_a_car_without_tyre_model_follows_the_same_rule():
    unit = PowerUnit()
    sim = BatchSim(["Monza"], 1, CORRECTED, plain=True, effects=[unit])
    sim.free_drive = True
    unit.set_mode(0, ers="deploy")
    sim.place(0, s=0.0, speed=70.0)
    p, start = matched_engine(CORRECTED), unit.store.charge[0]
    for _ in range(20):
        sim.step(np.array([[0.0, 1.0]]))
    assert unit.store.deployed[0] == pytest.approx(p.mguk_power / p.mguk_efficiency - p.mguh_power, rel=0.02)
    assert start - unit.store.charge[0] == pytest.approx(unit.store.deployed[0], rel=1e-6)


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_impossible_shares_are_refused(bad):
    with pytest.raises(ValueError):
        ConditionParams(mguh_direct=bad)
