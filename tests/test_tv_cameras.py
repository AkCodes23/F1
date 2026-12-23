"""Television cameras: where they stand, which one films, and how softly they follow. No window needed."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.road import load_road
from f1sim.viewer.landscape import BARRIER_M, STREET_BARRIER_M
from f1sim.viewer.terrain import drawn_height
from f1sim.viewer.themes import THEMES
from f1sim.viewer.trackside import barrier_distances
from f1sim.viewer.tv_cameras import FOV, STAY_M, Follower, Helicopter, Hiding, Operator, TvCameras


@pytest.fixture(scope="module", params=["Spielberg", "Monaco", "Singapore"])
def placed(request):
    track = (road := load_road(request.param, CARS["f1-2025"])).track
    away = barrier_distances(track, STREET_BARRIER_M if THEMES[request.param].street else BARRIER_M)
    return track, TvCameras(track, drawn_height(road)[0], away)


def pose_at(track, s, speed=0.0):
    x, y, heading = track.pose_at(s % track.length, 0.0)
    return np.array([x, y, 0.0, heading, 0.0, 0.0])


def test_the_whole_lap_is_filmed_and_no_camera_stands_on_the_road(placed):
    track, cameras = placed
    towers = cameras.towers
    assert towers[0].start == 0 and sum(t.length for t in towers) == pytest.approx(track.length)
    assert len(towers) >= track.length / 400
    for tower in towers:
        away = np.hypot(*(track.centre - np.array(tower.place)[[0, 2]]).T)
        i = int(away.argmin())
        assert away[i] > min(track.w_left[i], track.w_right[i]) - 0.5 or tower.place[1] > 9, tower


def test_each_place_has_its_camera_and_the_change_does_not_flicker(placed):
    track, cameras = placed
    now, changes = None, 0
    for s in np.arange(0, track.length, 2.0):
        k = cameras.at(s, now)
        changes += now is not None and k != now
        now = k
    assert changes == len(cameras.towers) - 1
    edge = cameras.towers[1].start
    assert cameras.at(edge + STAY_M / 2, 0) == 0 and cameras.at(edge + STAY_M + 1, 0) == 1 and cameras.at(edge + 1) == 1


def test_the_picture_keeps_the_car_in_its_middle_part_for_a_lap(placed):
    track, cameras = placed
    operator, dt, s, cuts, last = Operator(cameras), 1 / 60, 0.0, 0, None
    while s < track.length:
        pose = pose_at(track, s)
        pose[2] = np.interp(s, track.s, cameras._height)
        shot = operator.film(pose, s, dt)
        to = np.array([pose[0], pose[2] + 0.4, pose[1]]) - shot.position
        down, turn = np.radians(shot.rotation[:2])
        way = np.array([np.sin(turn) * np.cos(down), -np.sin(down), np.cos(turn) * np.cos(down)])
        off = np.degrees(np.arccos(to @ way / np.linalg.norm(to)))
        assert off < 0.45 * shot.fov, (s, off, shot.fov)
        assert FOV[0] <= shot.fov <= FOV[1]
        cuts += last is not None and operator.camera != last
        bend = np.interp(s, track.s, np.abs(track.curvature))
        last, s = operator.camera, s + min(85.0, np.sqrt(35 / max(bend, 1e-4))) * dt
    assert cuts >= 5


def test_a_wall_hides_and_a_low_one_does_not():
    wall = np.array([(50, 0, -20), (50, 10, -20), (50, 10, 20), (50, 0, 20)], float)
    faces = np.array([(0, 1, 2), (0, 2, 3)])
    hiding = Hiding([(wall, faces)], (-10, -30), (110, 30))
    eye = np.array([0.0, 6.0, 0.0])
    assert not hiding.sees(eye, np.array([[100.0, 0.6, 0.0]]))[0] and hiding.sees(eye, np.array([[30.0, 0.6, 0.0]]))[0]
    wall[:, 1] *= 0.1
    assert Hiding([(wall, faces)], (-10, -30), (110, 30)).sees(eye, np.array([[100.0, 0.6, 0.0]]))[0]


def test_a_follower_keeps_up_with_even_motion_and_jumps_after_a_reset():
    follower = Follower(0.18, 40.0)
    for k in range(200):
        at = follower.go(np.array([k * 1.2, 0.0, 0.0]), 1 / 60)
    assert abs(at[0] - 199 * 1.2) < 0.2
    assert follower.go(np.array([5000.0, 0, 0]), 1 / 60)[0] == 5000


def test_the_helicopter_looks_down_at_the_car():
    track = load_road("Spielberg", CARS["f1-2025"]).track
    helicopter = Helicopter()
    for s in np.arange(0, 600, 1.2):
        shot = helicopter.film(pose_at(track, s), 1 / 60)
    assert shot.position[1] > 40 and 20 < shot.rotation[0] < 60
