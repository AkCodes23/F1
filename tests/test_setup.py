"""Wings, brake bias and final drive (car/setup.py, sim/garage.py)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.car.setup import Setup, tuned
from f1sim.race.weekend import Weekend
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, NEUTRAL
from f1sim.sim.garage import Garage
from f1sim.sim.power_unit import PowerUnit
from f1sim.validate_setup import lap

CAR = CARS["f1-2025"]
LOW, HIGH = Setup(front_wing=-1, rear_wing=-1), Setup(front_wing=1, rear_wing=1)


def after(sim, seconds, actions, speed):
    for c in range(sim.n_cars):
        sim.place(c, s=0.0, speed=speed)
    sim.free_drive = True
    for _ in range(round(seconds / sim.dt)):
        sim.step(actions)
    return sim.v.copy()


def test_the_standard_setup_is_the_same_car():
    assert tuned(CAR, Setup()) is CAR


def test_little_wing_wins_at_monza_and_much_wing_at_monaco():
    (monza_low, fast), (monza_high, slow) = lap("Monza", LOW), lap("Monza", HIGH)
    assert monza_low < monza_high and fast > slow + 5 / 3.6
    assert lap("Monaco", HIGH)[0] < lap("Monaco", LOW)[0]


def test_each_wing_moves_the_balance_its_way():
    assert tuned(CAR, Setup(front_wing=1)).aero_front > CAR.aero_front > tuned(CAR, Setup(rear_wing=1)).aero_front


def test_cars_in_one_simulation_match_cars_built_with_that_setup():
    garage = Garage()
    mixed = BatchSim(["Monza"], 2, "f1-2025", effects=[garage], plain=True)
    setup = Setup(front_wing=-1, rear_wing=-0.8, brake_bias=0.52)
    garage.fit(1, setup)
    alone = BatchSim(["Monza"], 1, tuned(CAR, setup), plain=True)
    for pedal, speed in ((1.0, 70.0), (-1.0, 80.0)):
        both = after(mixed, 2, np.tile([0.0, pedal], (2, 1)), speed)
        assert both[1] == pytest.approx(after(alone, 2, np.array([[0.0, pedal]]), speed)[0], abs=0.02)
        assert abs(both[0] - both[1]) > 0.05


def test_short_gears_cost_top_speed():
    ends = []
    for drive in (1.0, 1.1):
        sim = BatchSim(["Monza"], 1, tuned(CAR, Setup(final_drive=drive)), plain=True, effects=[Garage()])
        ends.append(after(sim, 4, np.array([[0.0, 1.0]]), 92.0)[0])
    assert ends[1] < ends[0] - 0.1


def test_the_power_unit_keeps_the_brake_dial():
    garage, unit = Garage(), PowerUnit()
    sim = BatchSim(["Monza"], 2, "f1-2025", effects=[garage, unit])
    garage.fit(1, Setup(brake_bias=0.60))
    cond = np.tile(NEUTRAL, (2, 1))
    for effect in (garage, unit):
        effect.before(sim, cond, np.tile([0.0, -1.0], (2, 1)))
    assert cond[:, COND["brake_front"]] == pytest.approx([1, 0.60 / CAR.brake_front])


def test_settings_out_of_range_and_gears_per_car_are_refused():
    for wrong in ({"front_wing": 1.5}, {"brake_bias": 0.9}, {"final_drive": float("nan")}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            Setup(**wrong)
    garage = Garage()
    BatchSim(["Monza"], 1, "f1-2025", effects=[garage])
    with pytest.raises(ValueError, match="share their gears"):
        garage.fit(0, Setup(final_drive=1.05))


def test_parc_ferme_notices_another_rear_wing():
    weekend = Weekend(2025, {0: "A"}, laps=1)
    weekend.set_up(0, Setup().sheet())
    weekend.parc_ferme.enter(0, weekend.setups[0])
    assert "rear_wing" in weekend.set_up(0, Setup(rear_wing=0.5).sheet())
