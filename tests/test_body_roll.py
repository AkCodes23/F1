"""Four corners: a kerb under one side lifts that side (sim/body_roll.py with Wheels and Ride)."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.body_roll import roll_body, roll_numbers
from f1sim.sim.wheels import FL, FR, RL, RR, WheelParams, Wheels

CAR = race_car(CORRECTED, "Monza")
STIFF, INERTIA, TRACK, H = 1.2e6, 150.0, 1.6, 0.03


def rolled(rise, side_moment=0.0, steps=40, speed=60.0, roll_front=0.5, dt=0.05):
    """(lean, N moved to the right wheels) after every step on kerbs of `rise` (m, FL FR RL RR)."""
    numbers = roll_numbers(STIFF, INERTIA, 0.3, 1.0, dt)
    lean, edge, moved, seen = np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), []
    for _ in range(steps):
        roll_body(0, lean, edge, moved, np.array([rise], dtype=float), roll_front, side_moment, speed, TRACK, numbers)
        seen.append((lean[0, 0], *moved[0]))
    return np.array(seen)


def test_a_steady_bend_moves_the_load_that_physics_asks_for():
    moment = 805 * 30.0 * 0.3
    lean, front, rear = rolled([0] * 4, moment, roll_front=0.6)[-1]
    assert lean == pytest.approx(moment / STIFF, rel=1e-3)
    assert front + rear == pytest.approx(moment / TRACK, rel=1e-3) and front / rear == pytest.approx(1.5, rel=1e-3)


def test_both_left_wheels_on_a_kerb_lift_the_left_side_and_leave_no_load_behind():
    seen = rolled([H, 0, H, 0], dt=0.01, steps=100)
    assert seen[-1, 0] == pytest.approx(H / TRACK, rel=1e-3)  # leaning to the right by the slope between the wheels
    assert seen[0, 1] < -1000 and np.abs(seen[-1, 1:]).max() < 5  # first a blow to the left wheels, then none


def test_a_fast_blow_is_over_within_a_control_step():
    """At 216 km/h a wheel climbs in 17 ms and the body swings back in 35: the mean over 50 ms is small. Tyres feel the mean."""
    assert np.abs(rolled([H, 0, H, 0], speed=60.0)[0, 1:]).max() < 500


def test_one_wheel_on_a_kerb_stays_loaded_across_the_corners():
    front, rear = rolled([H, 0, 0, 0])[-1, 1:]
    assert front == pytest.approx(-rear, rel=1e-3)
    assert front == pytest.approx(-(STIFF / 4) * H / TRACK / TRACK, rel=1e-3)  # two springs of K/2 in a row


def test_roll_dies_out_and_never_grows():
    seen = np.abs(rolled([0, 0, 0, 0], 0.0, steps=1))
    assert seen.max() == 0
    assert np.isfinite(rolled([H, 0, 0, H], 5e3, steps=400, speed=0.0)).all()


def on_kerb(body_roll):
    """The car with both left wheels on a kerb, as Wheels sees it."""
    wheels = Wheels(WheelParams(body_roll=body_roll))
    sim = BatchSim(["Monza"], 1, CAR, effects=[wheels])
    sim.free_drive = True
    k = int(np.flatnonzero(sim._kerb[0])[3])
    sim.place(0, sim.tracks[0].s[k], lateral=sim.tracks[0].w_left[k] - 0.5 * CAR.track_width + 0.5, speed=10.0)
    for _ in range(2):
        sim.step(np.zeros((1, 2)))
    return sim, wheels


def test_wheels_hands_the_kerb_to_the_body():
    sim, wheels = on_kerb(True)
    assert wheels._rise[0, FL] > 0 and wheels._rise[0, FR] == 0
    assert 0 < wheels.lean[0, 0] < 2 * wheels._rise[0].max() / CAR.track_width
    for axle, (left, right) in enumerate(((FL, FR), (RL, RR))):
        assert wheels.load[0, right] - wheels.load[0, left] == pytest.approx(2 * wheels._rolled[0, axle], rel=1e-6)
    sim.place(0, 0.0)
    assert not wheels.lean.any() and not wheels._edge.any()


def test_off_by_default_and_without_a_trace():
    _, wheels = on_kerb(False)
    assert WheelParams().body_roll is False and not wheels.lean.any()


@pytest.mark.parametrize("bad", ["roll_stiffness", "roll_inertia", "roll_damping", "kerb_climb"])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        WheelParams(**{bad: 0.0})
