"""Engine braking, gear changes, lock-up and wheelspin (sim/drivetrain.py)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivetrain import Drivetrain, DrivetrainParams
from f1sim.sim.dynamics import FORCE

CAR = CARS["f1-2025"]


def drive(effects, speed, pedal, seconds, steer=0.0):
    sim = BatchSim(["Monza"], 1, CAR, plain=True, effects=effects)
    sim.free_drive = True
    sim.place(0, s=0.0, speed=speed)
    for _ in range(round(seconds / sim.dt)):
        sim.step(np.array([[steer, pedal]]))
    return sim


def test_everything_off_is_exactly_the_car_without_it():
    off = DrivetrainParams(friction_power=0.0, shift_s=0.0, slide_loss=0.0)
    for pedal in (1.0, 0.0, -1.0):
        with_it, without = drive([Drivetrain(off)], 60, pedal, 1.0, 0.1), drive([], 60, pedal, 1.0, 0.1)
        assert with_it.v[0] == without.v[0] and with_it.yaw_rate[0] == without.yaw_rate[0]


def test_lifting_off_slows_the_car_by_about_a_tenth_of_g_more():
    without, with_it = drive([], 60, 0.0, 0.5), drive([Drivetrain()], 60, 0.0, 0.5)
    extra = (without.v[0] - with_it.v[0]) / 0.5
    assert 0.5 < extra < 3.0


def test_engine_braking_is_gone_on_the_throttle_and_hidden_under_the_brakes():
    for pedal in (1.0, -1.0):
        params = DrivetrainParams(shift_s=0.0)
        assert drive([Drivetrain(params)], 60, pedal, 0.5).v[0] == pytest.approx(drive([], 60, pedal, 0.5).v[0], abs=1e-9)


def test_the_first_touch_of_the_brakes_never_slows_less_than_coasting():
    assert drive([Drivetrain()], 60, -0.01, 0.5).v[0] <= drive([Drivetrain()], 60, 0.0, 0.5).v[0] + 1e-9


def test_engine_braking_does_not_roll_a_standing_car_backwards():
    sim = drive([Drivetrain()], 2.0, 0.0, 20)
    assert 0 <= sim.v[0] < 0.5


def test_gear_changes_cost_time_in_proportion_to_their_length():
    ends = [drive([Drivetrain(DrivetrainParams(shift_s=s))], 20, 1.0, 8).v[0] for s in (0.0, 0.003, 0.05)]
    assert ends[0] > ends[1] > ends[2]
    assert ends[0] - ends[1] < 0.1   # a seamless gearbox is hardly felt


def test_locked_wheels_brake_less():
    normal = drive([], 45, -1.0, 0.5)
    locked = drive([Drivetrain(DrivetrainParams(slide_loss=0.2))], 45, -1.0, 0.5)
    assert locked.v[0] > normal.v[0] + 1


def test_half_the_pedal_at_speed_does_not_lock():
    params = DrivetrainParams(slide_loss=0.2)
    assert drive([Drivetrain(params)], 80, -0.4, 0.2).v[0] == pytest.approx(drive([], 80, -0.4, 0.2).v[0], abs=1e-9)


def test_too_much_throttle_in_a_slow_gear_spins_the_wheels():
    params = DrivetrainParams(slide_loss=0.2)
    assert drive([Drivetrain(params)], 12, 1.0, 1.0).v[0] < drive([], 12, 1.0, 1.0).v[0] - 0.3


@pytest.mark.parametrize("pedal", [-0.02, -0.05, -0.3, -1.0])
def test_what_the_engine_holds_back_is_neither_brake_heat_nor_harvest(pedal):
    """The rear axle gives what was asked; the engine's part of it never reaches the discs or the motor."""
    without, with_it = drive([], 80, pedal, 0.2), drive([Drivetrain()], 80, pedal, 0.2)
    engine = 75e3 * (with_it.rpm[0] / 11000) ** 2
    left = max(without.force[0, FORCE["brake_rear_w"]] - engine, 0)
    assert with_it.force[0, FORCE["brake_rear_w"]] == pytest.approx(left, rel=0.01, abs=1e3)


@pytest.mark.parametrize("speed, pedal, share", [(80, 0.0, 1), (80, -1.0, 1), (80, 0.05, 0.5), (80, 1.0, 0), (5, 0.0, 0.25)])
def test_it_reports_the_power_that_the_engine_takes(speed, pedal, share):
    sim = drive([Drivetrain()], speed, pedal, 0.2)  # the engine speed is known after the first step
    channel, = sim.effects[0].channels()
    step = type("Step", (), {"sim": sim})
    full = 75 * (sim.rpm[0] / 11000) ** 2
    assert channel.name == "engine_braking" and channel.read(step)[0] == pytest.approx(share * full, rel=0.12, abs=0.1)


@pytest.mark.parametrize("field, value", [("friction_power", -1.0), ("shift_s", np.nan), ("slide_loss", 0.9)])
def test_impossible_values_are_refused(field, value):
    with pytest.raises(ValueError):
        DrivetrainParams(**{field: value})


def test_forces_stay_finite():
    sim = drive([Drivetrain(DrivetrainParams(slide_loss=0.3))], 30, 1.0, 5.0, 0.5)
    assert np.isfinite(sim.force).all() and sim.force[0, FORCE["engine_w"]] >= 0
