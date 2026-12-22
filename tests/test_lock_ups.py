"""Wheels that lock when the pedal asks for more than a tyre holds (sim/flat_spots.py), and feet that err (race/pedal_feel.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.race.pedal_feel import PedalFeel, PedalParams
from f1sim.race.realism import RACE_DAY, SEASON, Realism
from f1sim.sim.batch import BatchSim
from f1sim.sim.flat_spots import FlatSpotParams, FlatSpots
from f1sim.sim.dynamics import FORCE
from f1sim.sim.full import all_effects
from f1sim.sim.wheels import Wheels

CAR = "f1-2025-calibrated"


def stop(pedal, params=FlatSpotParams(brake_locks=True), steer=0.0, speed=60.0, aided=False, steps=10):
    spots = FlatSpots(params)
    sim = BatchSim(["Monza"], 1, CAR, plain=True, wearing=True, effects=[Wheels(), spots])
    sim.free_drive = True
    sim.fit(0, tyre_temp=100)
    sim.place(0, 100.0, speed=speed)
    spots.aided[:] = aided
    seen = np.zeros(4)
    for _ in range(steps):
        sim.step(np.array([[steer, pedal]]))
        seen = np.maximum(seen, spots.locked[0])
    return sim, spots, seen


def test_a_full_pedal_locks_the_wheels_and_a_moderate_one_does_not():
    assert stop(-1.0)[2][:2].min() > 0.9
    assert not stop(-0.45)[2].any()


def test_locked_wheels_stop_the_car_later_and_get_flat_spots():
    locked, spots, _ = stop(-1.0)
    aided, round_ones, seen = stop(-1.0, aided=True)
    assert locked.v[0] > aided.v[0] + 0.5
    assert spots.flat[0].max() > 0.05
    assert not seen.any() and not round_ones.flat.any()


def test_the_inner_front_wheel_locks_first_on_the_way_into_a_corner():
    _, spots, _ = stop(-0.5, steer=0.3, steps=6)    # to the left
    assert spots.use[0, 0] > spots.use[0, 1] > 0


def test_cornering_alone_does_not_make_a_light_touch_of_the_brake_lock_a_wheel():
    _, spots, seen = stop(-0.05, steer=0.3)
    assert abs(spots._sim.force[0, FORCE["ay"]]) > 20 and not seen.any()


def test_off_unless_asked_for():
    assert not stop(-1.0, params=FlatSpotParams())[2].any()
    assert not RACE_DAY.lock_ups and not SEASON.lock_ups
    of = lambda **flags: next(e for e in all_effects(corrected=True, **flags) if isinstance(e, FlatSpots)).params.brake_locks
    assert not of() and of(lock_ups=True)


@pytest.mark.parametrize("bad", [dict(use_full=1.0), dict(locked_grip=1.0)])
def test_bad_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        FlatSpotParams(**bad)


def feet(n=400, **params):
    race = SimpleNamespace(sim=SimpleNamespace(n_cars=n, dt=0.05), seed=3)
    spots = SimpleNamespace(locked=np.zeros((n, 4)), aided=None, full=np.zeros((n, 4)))
    spots.at_full_pedal = lambda: spots.full
    return PedalFeel(race, spots, PedalParams(**params)), spots


def test_each_braking_misses_the_pressure_a_little_and_the_driver_corrects_it():
    foot, _ = feet()
    everyone = np.ones(400, dtype=bool)
    actions = np.column_stack([np.zeros(400), np.full(400, -0.5)])
    first = foot.apply(actions, everyone)[:, 1]
    for _ in range(60):
        later = foot.apply(actions, everyone)[:, 1]
    assert 0.02 < np.std(first / -0.5) < 0.15 and abs(np.mean(first / -0.5) - 1) < 0.02
    assert np.std(later) < 0.1 * np.std(first)


def test_the_throttle_and_the_pedals_of_others_are_left_alone():
    foot, spots = feet()
    who = np.arange(400) < 200
    actions = np.column_stack([np.zeros(400), np.where(np.arange(400) % 2, 0.7, -0.5)])
    out = foot.apply(actions, who)
    assert np.array_equal(out[200:], actions[200:]) and np.array_equal(out[1::2], actions[1::2])
    assert spots.aided[200:].all() and not spots.aided[:200].any()


def test_a_driver_lets_go_of_a_locked_wheel_after_a_moment():
    foot, spots = feet(spread=0.0)
    everyone = np.ones(400, dtype=bool)
    actions = np.column_stack([np.zeros(400), np.full(400, -0.8)])
    foot.apply(actions, everyone)
    spots.locked[0, 0] = 1.0
    pedals = [foot.apply(actions, everyone)[0, 1] for _ in range(6)]
    assert pedals[0] == -0.8 and pedals[-1] > -0.6
    assert foot.lock_ups[0] == 1 and foot.lock_ups[1] == 0


def test_a_driver_eases_the_pedal_for_the_lightest_tyre():
    foot, spots = feet(spread=0.0)
    everyone = np.ones(400, dtype=bool)
    actions = np.column_stack([np.zeros(400), np.full(400, -0.8)])
    spots.full[0], spots.full[1] = [2.0, 0.9, 0.6, 0.5], 1.0
    out = foot.apply(actions, everyone)[:, 1]
    assert out[0] == pytest.approx(-foot.params.margin / 2.0) and out[1] == -0.8


def test_the_flag_belongs_to_a_race():
    assert Realism(lock_ups=True).lock_ups
