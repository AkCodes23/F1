"""Cars that are out are taken off the road by a crane: when, from where, and that the race does not notice."""
import subprocess
import sys

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.race.race import CLEARED_AFTER_S
from f1sim.track.road import load_road
from f1sim.viewer.recovery_plan import (APART_M, BED_M, GONE_S, LATE_S, LIFT_S, ROAD_ROOM_M, Roadside, late, moment)
from f1sim.viewer.trackside import barrier_distances

FENCE_M = 4.0


def roadside(name, **more):
    track = load_road(name, CARS["f1-2025"]).track
    return Roadside(track, barrier_distances(track, 17.0), lambda p: np.zeros(len(p)), **more)


def wreck(track, s, lateral, turned=0.7):
    x, y, heading = track.pose_at(s, lateral)
    return np.array([x, y, 0.0, heading + turned, 0.0, 0.0])


@pytest.fixture(scope="module")
def spielberg():
    return roadside("Spielberg")


def test_the_car_hangs_above_the_others_when_the_race_stops_counting_it(spielberg):
    car = wreck(spielberg.track, 1500.0, 2.0)
    way = spielberg.way_to(1500.0, 2.0)
    for still_after in (0.0, 3.0, LATE_S):
        now = moment(CLEARED_AFTER_S - late(still_after), car, way)
        assert now.holds and now.car[2] > 1.1


def test_it_goes_from_the_road_onto_the_lorry_without_a_jump(spielberg):
    for s, lateral, turned in ((1500.0, 2.0, 0.7), (300.0, -4.0, 3.0), (2500.0, 7.0, -1.8)):
        car, way = wreck(spielberg.track, s, lateral, turned), spielberg.way_to(s, lateral)
        assert np.allclose(moment(LIFT_S - 1.0, car, way).car, car)
        steps = [moment(t, car, way) for t in np.arange(LIFT_S - 1.0, GONE_S, 0.05)]
        at = np.array([now.car for now in steps])
        assert np.linalg.norm(np.diff(at[:, :3], axis=0), axis=1).max() < 1.5
        assert np.abs(np.diff(np.unwrap(at[:, 3]))).max() < 0.1
        end = steps[-1]
        assert np.isclose(np.hypot(*(end.car[:2] - end.lorry[:2])), abs(BED_M[0]), atol=0.01) and not end.holds
        assert np.isclose(end.car[2], end.lorry[2] + BED_M[1], atol=0.01)
    assert moment(GONE_S, car, way) is None and moment(0.0, car, way) is None


def test_it_swings_over_the_fence_and_not_through_it(spielberg):
    track, checked = spielberg.track, 0
    for s in np.arange(0.0, track.length, 400.0):
        car, way = wreck(track, s, 0.0), spielberg.way_to(s, 0.0)
        for t in np.arange(LIFT_S, GONE_S, 0.1):
            now = moment(t, car, way)
            place = track.project(now.car[0], now.car[1], hint_s=s)
            k = int(place.s / track.length * len(track.s)) % len(track.s)
            side = 0 if place.lateral > 0 else 1
            fence = (track.w_left, track.w_right)[side][k] + spielberg.away[k, side]
            if now.holds and abs(abs(place.lateral) - fence) < 1.0:
                assert now.car[2] > FENCE_M
                checked += 1
    assert checked > 20


@pytest.mark.parametrize("name", ["Spielberg", "Monaco", "Jeddah"])
def test_no_lorry_stands_or_drives_on_a_road(name):
    side = roadside(name)
    for s in np.linspace(0, side.track.length, 40, endpoint=False):
        for lateral in (-8.0, 0.0, 8.0):
            way = side.way_to(s, lateral)
            distance, i = side._tree.query(way.points[1:-1])
            assert (distance - side._half[i] >= ROAD_ROOM_M - 1e-6).all()
            assert np.hypot(*(way.at(0.0)[:2] - side.track.pose_at(s, lateral)[:2])) < 45


def test_two_lorries_keep_apart_and_one_stands_clear_of_buildings(spielberg):
    first = spielberg.way_to(1500.0, 0.0).at(0.0)[:2]
    second = spielberg.way_to(1504.0, 0.0, [first]).at(0.0)[:2]
    assert np.hypot(*(second - first)) > 0.7 * APART_M
    house = lambda p: np.where(np.hypot(*(p - first).T) < 6, 9.0, -np.inf)
    built = roadside("Spielberg", top=house)
    assert np.hypot(*(built.way_to(1500.0, 0.0).at(0.0)[:2] - first)) > 6
    everywhere = roadside("Spielberg", top=lambda p: np.full(len(p), 9.0)).way_to(1500.0, 0.0)
    assert everywhere.pivot > 9.0            # the crane stands above the buildings


WINDOW = """
import numpy as np
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.race import RaceView, open_window
from f1sim.viewer.recovery_plan import GONE_S
from f1sim.race.race import CLEARED_AFTER_S
app = open_window("test", offscreen=True)

def throw_out(race, c):
    x, y, heading = race.sim.tracks[0].pose_at(1500.0, 1.0)
    race.sim.carry(c, x, y, heading + 0.5, 0.0)
    race.out[c] = True

def session():
    made = RaceSession("Spielberg", cars=4, laps=3, seed=1)
    while made.race.t < 3:
        made.step()
    return made

view, bare = RaceView(session(), "", ""), session()
view.ignore = True
race, c = view.session.race, 3
throw_out(race, c)
throw_out(bare.race, c)
began, seen = race.t, set()
while race.t - began < GONE_S + 1.0:
    before = race.t
    view.advance(0.05)
    while bare.race.t < race.t - 1e-6:
        bare.step()
    car, job = view.cars[c], view.stage.recovery.jobs[c]
    if race.cleared[c] and not car.isHidden():
        moved = np.hypot(car.getX() - job.car[0], car.getZ() - job.car[1])       # the lorry may drive downhill with it
        assert car.getY() > job.car[2] + 1.0 or moved > 6.0, (race.t - began, car.getY(), job.car[2], moved)
        seen.add("in the air or on the lorry")
    if job.lorry:
        seen.add("lorry")
assert seen == {"lorry", "in the air or on the lorry"}
assert car.isHidden() and job.lorry is None and view.stage.recovery.gone.tolist() == [False, False, False, True]
assert not any(other.isHidden() for other in view.cars[:3])
for name in ("x", "y", "v", "heading"):                       # the picture changes nothing
    assert np.array_equal(getattr(race.sim, name), getattr(bare.race.sim, name)), name
app.step()

race.recover(c)                                                # somebody drives on with it
view.advance(0.05)
assert not car.isHidden() and not view.stage.recovery.jobs

throw_out(race, c)
for _ in range(180):                                           # a new race while the crane is at work
    view.advance(0.05)
assert view.stage.recovery.jobs[c].lorry
view.input("q")
view.advance(0.05)
view.restart()
view.advance(0.05)
assert not view.stage.recovery.jobs and not any(m.isHidden() for m in view.cars)
"""


def test_the_window_takes_the_car_away_and_the_race_stays_the_same():
    pytest.importorskip("ursina")
    done = subprocess.run([sys.executable, "-c", WINDOW], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
