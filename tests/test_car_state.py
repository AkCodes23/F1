"""What a car shows of its own state, read from a stand-in for the simulation, and the smoke that comes of it."""
from types import SimpleNamespace as Some

import numpy as np
import pytest

from f1sim.sim.damage import Damage
from f1sim.sim.flat_spots import FlatSpots
from f1sim.sim.ride import Ride
from f1sim.sim.weather import Sky
from f1sim.viewer.car_state import FLASH_HZ, NOSE_GONE, SPARKS_FULL_N, CarState


def effect(kind, **values):
    """One of the simulation's effects, with nothing but these values."""
    made = object.__new__(kind)
    made.__dict__.update(values)
    return made


def sim(*effects, **changes):
    n = 2
    values = dict(n_cars=n, effects=effects, v=np.full(n, 60.0), vy=np.zeros(n), drs=np.zeros(n, bool), condition=None, lateral=np.zeros(n),
                  left=np.full(n, 6.0), right=np.full(n, 6.0))
    return Some(**{**values, **changes})


def test_a_plain_simulation_shows_nothing():
    state = CarState(sim())
    assert not state.brakes().any() and not state.noses().any() and not state.lamps(0.0).any()
    assert not state.smoke().any() and not state.dust().any() and not state.sparks().any()


def test_the_flap_opens_and_shuts_within_a_moment():
    world = sim(drs=np.array([True, False]))
    state = CarState(world)
    first = state.flaps(0.05).copy()
    assert 0 < first[0] < 1 and first[1] == 0 and state.flaps(0.5)[0] == 1
    world.drs[:] = False
    assert state.flaps(0.5)[0] == 0


def test_hot_discs_glow():
    discs = Some(state=Some(disc_front=np.array([300.0, 900.0]), disc_rear=np.array([300.0, 2000.0])))
    glow = CarState(sim(condition=discs)).brakes()
    assert not glow[0].any() and 0 < glow[1, 0] < 1 and glow[1, 1] == 1


def test_a_broken_wing_is_gone():
    broken = effect(Damage, nose=np.array([NOSE_GONE - 0.1, NOSE_GONE + 0.1]))
    assert CarState(sim(broken)).noses().tolist() == [0, 1]


def test_the_rear_light_flashes_in_the_rain_and_nothing_smokes_there():
    wet = effect(Sky, weather=Some(rain=2.0), depth=np.zeros(3))
    state = CarState(sim(wet, vy=np.full(2, 30.0)))
    seen = [state.lamps(1 / FLASH_HZ / 2)[0] for _ in range(6)]
    assert max(seen) == 1 and min(seen) < 0.2 and not state.smoke().any()


def test_locked_and_sliding_tyres_smoke():
    locked = effect(FlatSpots, locked=np.array([[1, 0, 0, 0], [0, 0, 0, 0]], float))
    smoke = CarState(sim(locked)).smoke()
    assert smoke[0].tolist() == [1, 0, 0, 0] and not smoke[1].any()
    sliding = CarState(sim(vy=np.array([0.0, 30.0]))).smoke()
    assert not sliding[0].any() and sliding[1, 2] == 1


def test_dust_beside_the_road_and_sparks_from_a_plank_that_grinds():
    assert CarState(sim(lateral=np.array([0.0, 9.0]))).dust().tolist()[0] == 0 < CarState(sim(lateral=np.array([0.0, 9.0]))).dust()[1]
    grinding = effect(Ride, touching=np.array([[0.0, 0.0], [SPARKS_FULL_N, 0.0]]))
    assert CarState(sim(grinding)).sparks().tolist() == [0, 1]


def test_reading_changes_nothing():
    world = sim(effect(FlatSpots, locked=np.ones((2, 4))), vy=np.full(2, 20.0), drs=np.ones(2, bool))
    before = {k: np.copy(v) for k, v in vars(world).items() if isinstance(v, np.ndarray)}
    state = CarState(world)
    for call in (state.brakes, state.noses, state.smoke, state.dust, state.sparks):
        call()
    state.flaps(0.1), state.lamps(0.1)
    assert all(np.array_equal(before[k], getattr(world, k)) for k in before)


def test_puffs_are_born_as_often_as_a_tyre_smokes_and_the_oldest_make_way():
    pytest.importorskip("ursina")
    from panda3d.core import NodePath

    from f1sim.viewer.particles import SMOKE_PER_S, Particles
    world = sim(effect(FlatSpots, locked=np.array([[1, 0, 0, 0], [0, 0, 0, 0]], float)))
    made = Particles(NodePath("scene"), CarState(world), np.zeros((4, 3)), 64)
    pose = np.zeros((2, 7))
    for _ in range(300):
        made.draw(pose, (0.0, 2.0, 0.0), 0.01)
    assert abs(made.smoke.born - 3 * SMOKE_PER_S) <= 2 and not made.sparks.born and made.smoke.rows.shape[0] == 64
    far = Particles(NodePath("scene"), CarState(world), np.zeros((4, 3)), 64)
    for _ in range(50):
        far.draw(pose, (5000.0, 2.0, 0.0), 0.01)
    assert not far.smoke.born
