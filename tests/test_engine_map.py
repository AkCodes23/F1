"""Engine power over rpm: the fuel-flow rule below 10,500 rpm, friction above it (sim/engine_map.py)."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import FORCE
from f1sim.sim.engine_map import REFERENCE_RPM, EngineMap, EngineMapParams, fuel_limit
from f1sim.sim.full import all_effects
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.wearing import DRIVELINE

CAR = race_car(CORRECTED, "Monza")


def flat_out(speed, gear, *effects, wearing=True):
    """A car after one step of full throttle on a flat road, in `gear` at `speed` (m/s)."""
    sim = BatchSim(["Monza"], 1, CAR, plain=True, wearing=wearing, effects=effects)
    sim.free_drive = True
    sim.place(0, 0.0, speed=speed)
    sim.gear[0] = gear
    sim.step(np.array([[0.0, 1.0]]))
    return sim


def speed_at(rpm, gear):
    return rpm / 60 * CAR.gear_m_per_rev[gear - 1]


@pytest.mark.parametrize("rpm, flow", [(8000, 77.5), (10000, 95.5), (10500, 100.0), (12000, 100.0)])
def test_the_fuel_flow_is_what_the_rules_allow(rpm, flow):
    assert fuel_limit(rpm) == pytest.approx(flow)


def test_power_peaks_where_the_fuel_stops_growing_and_is_one_at_the_reference():
    engine, rpm = EngineMap(), np.arange(7000, 12500, 50.0)
    share = engine.share(rpm)
    assert rpm[share.argmax()] == 10500 and engine.share(REFERENCE_RPM) == pytest.approx(1.0)
    assert 0.95 < engine.share(12000.0) < 0.99  # real straights: 598 of 624 kW with the motor in it


def test_only_the_engine_follows_its_speed_not_the_motor():
    rpm, gear = 9000.0, 7
    sim = flat_out(speed_at(rpm, gear), gear, engine := EngineMap())
    p = sim.condition.car_params[0]
    expected = DRIVELINE * (p.engine_power * engine.share(rpm) + p.mguk_power)
    # The automatic box changes down at once, so the engine is asked for the gear it was put in only by the effect itself
    assert engine.power[0] == pytest.approx(engine.share(rpm), rel=1e-6)
    assert sim.wearing._possible[0] == pytest.approx(expected, rel=1e-6)


def test_the_wheels_get_that_power_and_the_tank_loses_that_fuel():
    rpm, gear = 10400.0, 1
    for gear, rpm in ((7, 11200.0), (8, 10700.0)):
        sim = flat_out(speed_at(rpm, gear), gear, engine := EngineMap())
        p = sim.condition.car_params[0]
        wanted = DRIVELINE * (p.engine_power * engine.share(rpm) + p.mguk_power)
        assert sim.force[0, FORCE["engine_w"]] == pytest.approx(wanted, rel=2e-3)
        assert sim.condition.outputs.fuel_flow[0] == pytest.approx(100.0, rel=2e-3)


def test_a_slow_engine_burns_less():
    sim = flat_out(speed_at(8700.0, 3), 3, EngineMap())   # traction does not limit it at this speed in the air of a fast car
    assert sim.wearing._flow[0] == pytest.approx(float(fuel_limit(8700.0)) / 100)
    assert sim.condition.outputs.fuel_flow[0] < 84.0


def test_it_works_without_a_battery_model():
    speed = speed_at(11900.0, 7)
    plain, mapped = (flat_out(speed, 7, *e, wearing=False).force[0, FORCE["engine_w"]] for e in ((), (EngineMap(),)))
    assert 0.97 < mapped / plain < 0.99


def test_the_races_of_the_corrected_car_use_it_before_the_power_unit():
    kinds = [type(e) for e in all_effects(corrected=True)]
    assert kinds.index(EngineMap) < kinds.index(PowerUnit)
    assert EngineMap not in [type(e) for e in all_effects()]


@pytest.mark.parametrize("bad", [dict(friction_share=1.0), dict(friction_share=float("nan")), dict(friction_at=0.0)])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        EngineMapParams(**bad)
