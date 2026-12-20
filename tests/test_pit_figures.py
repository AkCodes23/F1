"""The crew as it is drawn: people with limbs that keep their length, who do at each moment what the stop says."""
import numpy as np
import pytest

from f1sim.race.pit_crew import plan_work
from f1sim.viewer.crew_figures import ARM_M, LEG_M, bodies, skeleton
from f1sim.viewer.crew_motion import CREW, car_lift, hubs, stances, wheels

WORK = plan_work(np.random.default_rng(4), 2.6)
TIMES = np.arange(-3.0, WORK.total + 3.0, 0.1)


def test_twenty_two_people_and_three_of_them_at_every_wheel():
    assert len(CREW) == 22
    assert [sum(p.corner == k for p in CREW) for k in range(4)] == [3, 3, 3, 3]


def test_arms_and_legs_keep_their_length_and_nobody_sinks_into_the_ground():
    for t in TIMES:
        joints = skeleton(stances(WORK, t, out=1))
        for a, b, long in (("shoulder", "elbow", ARM_M[0]), ("elbow", "hand", ARM_M[1]), ("hip", "knee", LEG_M[0]), ("knee", "ankle", LEG_M[1])):
            assert np.linalg.norm(joints[a] - joints[b], axis=-1) == pytest.approx(long, abs=1e-6)
        assert joints["ankle"][..., 1].min() > 0 and joints["knee"][..., 1].min() > 0.02
        assert 0.9 < joints["head"][:, 1].min() and joints["head"][:, 1].max() < 2.0


def test_nobody_moves_faster_than_a_person_can():
    last = None
    for t in np.arange(-3.0, WORK.total + 3.0, 0.05):
        now = stances(WORK, t, out=1)[:, :2]
        if last is not None:
            assert np.hypot(*(now - last).T).max() / 0.05 < 7.0, t
        last = now


def test_the_way_is_free_when_the_car_comes_and_when_it_goes():
    """The car is 2 m wide. Behind it and in front of it somebody may stand only while it stands."""
    for t in (-1.0, -0.6, WORK.total, WORK.total + 0.5):
        across = np.abs(stances(WORK, t, out=1)[:, 0])
        assert across.min() > 1.2, (t, [CREW[k].role for k in np.flatnonzero(across <= 1.2)])


def test_the_wheels_leave_the_car_and_the_new_ones_come_when_the_stop_says_so():
    hub = hubs()
    for corner, wheel in enumerate(WORK.wheels):
        at = lambda t: wheels(WORK, t)
        assert np.allclose(at(wheel.nut_off - 0.01)[0][corner], hub[corner], atol=0.12)
        assert np.linalg.norm(at(wheel.old_off + 0.01)[0][corner] - hub[corner]) > 0.8
        assert np.linalg.norm(at(wheel.nut_off)[1][corner] - hub[corner]) > 0.8
        assert np.allclose(at(wheel.new_on + 0.01)[1][corner], hub[corner], atol=0.12)
    assert car_lift(WORK, 0.0) == 0 and car_lift(WORK, WORK.total) == 0 and car_lift(WORK, WORK.wheels[0].new_on) > 0.04


def test_hands_hold_the_wheel_that_is_carried():
    wheel, corner = WORK.wheels[0], 0
    t = (wheel.nut_off + wheel.old_off) / 2
    off = next(k for k, p in enumerate(CREW) if p.role == "wheel off" and p.corner == corner)
    hands = skeleton(stances(WORK, t, out=1))["hand"][off]
    assert np.linalg.norm(hands - wheels(WORK, t)[0][corner], axis=-1).max() < 0.5


def test_the_drawing_is_small_enough_for_every_frame():
    points, colours, faces = bodies(stances(WORK, 1.0, out=-1), (0.1, 0.2, 0.8), (1.0, 0.8, 0.1))
    assert points.shape[1] == 3 and colours.shape == (len(points), 4) and faces.max() == len(points) - 1
    assert len(points) < 15000 and np.isfinite(points).all()
