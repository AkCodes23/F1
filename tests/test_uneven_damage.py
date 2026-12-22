"""Damage on one side pulls the car to that side (sim/damage.py with `sided`)."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import Damage, DamageParams, struck_side
from f1sim.sim.dynamics import COND, FORCE
from f1sim.sim.ride import Ride
from f1sim.sim.wheels import FL, FR, Wheels

CAR = race_car(CORRECTED, "Monza")
NEVER = dict(engine=0.0, gearbox=0.0, brakes=0.0, hydraulics=0.0, puncture=0.0, worn_puncture=0.0)


def make(sided=True, n=1):
    damage, wheels = Damage(DamageParams(**NEVER, sided=sided)), Wheels()
    sim = BatchSim(["Monza"], n, CAR, plain=True, effects=[wheels, damage, Ride()])
    sim.free_drive = True
    for c in range(n):
        sim.place(c, 0.0, speed=70.0)
    return sim, damage, wheels


def hit(damage, side, severity=8.0, car=0, front=True):
    damage.hit(np.array([car]), np.array([severity]), np.array([front]), np.array([side]))


def straight(sim, steps=30, steer=0.0):
    for _ in range(steps):
        sim.step(np.tile([steer, 0.6], (sim.n_cars, 1)))


def test_the_whole_damage_is_the_same_as_without_sides():
    even, odd = make(False)[1], make(True)[1]
    for damage in (even, odd):
        hit(damage, 1.0)
    assert even.nose[0] == odd.nose[0] > 0
    assert even.nose_side[0] == 0 and odd.nose_side[0] == pytest.approx(odd.nose[0])  # only the left half is broken


def test_neither_side_can_break_more_than_wholly():
    _, damage, _ = make()
    hit(damage, 1.0, severity=12.0)
    assert damage.nose[0] + damage.nose_side[0] <= 1.0 and damage.nose[0] - damage.nose_side[0] >= 0
    damage.rest = None
    hit(damage, -1.0, severity=14.0)
    assert damage.nose[0] == 1.0 and damage.nose_side[0] == 0.0


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_broken_side_pulls_the_car_to_it_and_unloads_its_wheel(side):
    sim, damage, wheels = make()
    hit(damage, side)
    straight(sim)
    assert np.sign(sim.yaw_rate[0]) == side and abs(sim.yaw_rate[0]) > 1e-3
    left, right = wheels.load[0, FL], wheels.load[0, FR]
    assert (right - left) * side > 200


def test_a_symmetrical_hit_does_not_pull():
    sim, damage, _ = make()
    hit(damage, 0.0)
    straight(sim)
    assert abs(sim.yaw_rate[0]) < 1e-9


def test_it_holds_better_to_one_side_than_to_the_other():
    sims = [make()[0:2] for _ in range(2)]
    turned = []
    for (sim, damage), steer in zip(sims, (1.0, -1.0)):
        hit(damage, 1.0)
        straight(sim, steps=25, steer=steer)
        turned.append(abs(sim.force[0, FORCE["ay"]]))
    assert turned[0] != pytest.approx(turned[1], rel=1e-3)


def test_without_sides_nothing_of_it_reaches_the_car():
    sim, damage, wheels = make(False)
    hit(damage, 1.0)
    cond = np.array(sim.cond)
    damage.before(sim, cond, np.zeros((1, 2)))
    assert cond[0, COND["yaw_push"]] == 0 and not wheels.tilt.any()


def test_a_new_nose_and_a_new_run_are_even():
    sim, damage, wheels = make()
    hit(damage, 1.0)
    damage.repair(0)
    assert damage.nose_side[0] == 0
    hit(damage, 1.0, front=False)
    straight(sim, 2)
    sim.place(0, 0.0)
    assert damage.floor_side[0] == 0 and not wheels.tilt.any()


def test_where_a_car_was_hit_follows_from_how_it_moved():
    mass, inertia, half_length, half_width = 800.0, 1100.0, 2.8, 1.0
    def struck(jx, jy, px, py):
        change = jx / mass, jy / mass, (px * jy - py * jx) / inertia
        return struck_side((np.array([50.0]), np.zeros(1), np.zeros(1)), tuple(np.array([a + b]) for a, b in zip((50.0, 0, 0), change)),
                           np.array([jx < 0]), mass, inertia, half_length, half_width)[0]
    assert struck(-4000, 0, 2.8, 0.7) == pytest.approx(0.7)
    assert struck(-4000, 500, 2.8, -0.4) == pytest.approx(-0.4)
    assert struck(3000, 200, -2.8, 0.5) == pytest.approx(0.5)     # from behind
    assert struck(-300, -3000, 1.0, 1.0) == 1.0                    # pushed to the right: hit on the left
