"""The logic of the race window: rows, messages, cameras, clicks and the slipstream mark. No window is opened."""
from types import SimpleNamespace as Some

import numpy as np
import pytest

from f1sim.viewer import cameras
from f1sim.viewer.car_mesh import build_car_parts
from f1sim.viewer.tv_cameras import looking
from f1sim.viewer.timing import (Row, announcement, lap_text, next_car, penalty_tag, rows_of, short_name, slipstream_mark, step_towards,
                                 stewards_note, where_text)

LEVEL = (10.0, 20.0, 3.0, 0.7, 0.0, 0.0)  # x, y, height, heading, climb, lean


def tower_row(car, place, status="racing"):
    return Some(car=car, place=place, number=10 + car, code="AAA", name=f"car{car}", gap="+1.0", tyre="soft", stops=1, status=status)


def test_rows_keep_the_order_of_the_race_and_mark_who_is_helped():
    session = Some(tower=lambda: [tower_row(2, 1), tower_row(0, 2), tower_row(1, None, "out")], helped=np.array([True, False, False]))
    rows = rows_of(session)
    assert [r.car for r in rows] == [2, 0, 1] and [r.helped for r in rows] == [False, True, False]
    assert rows[2].status == "out" and rows[0].number == 12


def test_without_a_race_the_car_that_came_furthest_is_on_top():
    sim = Some(n_cars=2, start=np.zeros(2), travelled=np.array([50.0, 900.0]), v=np.array([0.0, 60.0]), t=np.array([9.0, 9.0]),
               s=np.array([50.0, 900.0]), track_id=np.zeros(2, int), tracks=[Some(length=5000.0)], off=np.zeros(2, bool), laps=np.zeros(2, int))
    session = Some(sim=sim, labels=["ppo, 1.2M steps", "Expert"], telemetry=Some(best_lap=lambda c: None))
    first, second = rows_of(session)
    assert (first.car, first.name, first.gap) == (1, "Expert", "lap 1  18%")
    assert (second.name, second.detail, second.gap) == ("ppo", "1.2M steps", "standing")


def test_drivers_without_a_name_go_by_their_team():
    assert short_name(Row(0, 1, 3, "Rules 1", "", code="RBR")) == "RBR" and short_name(Row(0, 1, 3, "FlashSAC", "", code="RBR")) == "FLASHSAC"


def test_tab_goes_down_the_tower_and_back_to_the_top():
    rows = [Row(c, None, c, "", "") for c in (2, 0, 1)]
    assert [next_car(rows, c) for c in (2, 0, 1)] == [0, 1, 2]


def test_the_lap_counter_stops_at_the_last_lap():
    sim = Some(laps=np.array([10, 4]))
    assert lap_text(Some(sim=sim, laps=10), 1) == ("LAP", "10/10") and lap_text(Some(sim=sim), 1) == ("LAP", "5")


def test_the_telemetry_header_says_pit_for_a_car_in_its_box():
    on_road = {"lap": 3.0, "sector": 2.0, "lap_time": 61.5, "delta": -0.25, "delta_last": 0.1}
    assert where_text(on_road) == "Lap 3, sector 2   1:01.500   -0.25 to best, +0.10 to last"
    assert where_text({**on_road, "in_pit": 0.0, "delta": np.nan, "delta_last": np.nan}) == "Lap 3, sector 2   1:01.500"
    assert where_text({**on_road, "in_pit": 1.0, "off_track": 1.0}) == "Pit lane, lap 3   1:01.500"
    assert where_text({**on_road, "lap": 0.0, "delta": np.nan, "delta_last": np.nan}) == "Out lap, sector 2   1:01.500"


def test_race_control_is_only_shown_when_it_has_something_to_say():
    entry = lambda time, penalty: Some(time=time, car=1, reason="speeding in the pit lane", penalty=penalty)
    race = lambda t, said="", messages=(), log=(): Some(
        message=lambda: said, labels=["A", "B"], race=Some(t=t), control=Some(messages=list(messages), log=list(log)))
    assert announcement(Some()) == ("", "") and announcement(race(50.0)) == ("", "")
    assert announcement(race(50.0, "SAFETY CAR DEPLOYED")) == ("flag", "SAFETY CAR DEPLOYED")
    assert announcement(race(50.0, messages=[(48.0, "GREEN")])) == ("green", "GREEN")
    assert announcement(race(90.0, messages=[(48.0, "GREEN")])) == ("", "")
    assert announcement(race(50.0, log=[entry(48.0, "5 s")])) == ("penalty", "5 s PENALTY  B: speeding in the pit lane")
    assert announcement(race(50.0, log=[entry(48.0, "")])) == ("", "")  # only a warning
    assert announcement(race(90.0, log=[entry(48.0, "5 s")])) == ("", "")


def test_your_own_penalties_and_warnings_come_before_everything_else():
    entry = lambda time, car, penalty: Some(time=time, car=car, reason="track limits", penalty=penalty)
    session = lambda *log: Some(message=lambda: "SAFETY CAR DEPLOYED", labels=["A", "B"], player=1, race=Some(t=50.0), control=Some(messages=[], log=list(log)))
    assert announcement(session(entry(48.0, 1, "5 s"), entry(49.0, 0, "10 s"))) == ("penalty", "5 s PENALTY FOR YOU: track limits")
    assert announcement(session(entry(48.0, 1, ""))) == ("flag", "WARNING: track limits")
    assert announcement(session(entry(30.0, 1, "5 s"))) == ("flag", "SAFETY CAR DEPLOYED")


def test_a_penalty_is_noted_until_it_is_served_and_warnings_are_counted():
    book = Some(seconds=np.array([5.0, 0.0, 0.0]), drive_throughs=np.array([1, 0, 0]))
    control = Some(penalties=book, time_penalty=np.array([25.0, 0.0, 0.0]), warnings=np.array([4, 2, 0]),
                   log=[Some(car=0, reason="track limits, 4 times", penalty="5 s"), Some(car=1, reason="speeding", penalty="5 s")])
    session = Some(control=control)
    assert penalty_tag(session, 0) == "DT +5s" and penalty_tag(session, 1) == ""
    assert stewards_note(session, 0) == ("penalty", "DT +5s penalty: track limits, 4 times")
    assert stewards_note(session, 1) == ("warning", "Track limits: 2 of 3 warnings") and stewards_note(session, 2) == ("", "")
    assert stewards_note(Some(), 0) == ("", "")


@pytest.mark.parametrize("tow, mark", [(0.0, ""), (3.0, ""), (3.1, "-3% drag"), (18.2, "-18% drag")])
def test_the_slipstream_is_marked_above_three_per_cent(tow, mark):
    assert slipstream_mark({"tow": tow}) == mark


def test_no_mark_where_no_slipstream_is_simulated():
    assert slipstream_mark({}) == ""


def test_rows_glide_to_their_new_places_and_stop_there():
    y, to = np.array([0.0, 40.0]), np.array([40.0, 0.0])
    first = step_towards(y, to, 0.05)
    assert 0 < first[0] < 40 and 0 < first[1] < 40
    for _ in range(60):
        y = step_towards(y, to, 0.05)
    assert (y == to).all()


@pytest.mark.parametrize("pose", [LEVEL, (0.0, 0.0, 0.0, -2.0, 0.10, -0.08)])
def test_nothing_of_the_own_car_is_cut_off_by_the_onboard_camera(pose):
    shot = cameras.onboard(pose)
    right, up, ahead = cameras.car_axes(*pose[3:])
    parts = build_car_parts((1, 0, 0))
    wheels = [parts.front.vertices + hub for hub in parts.hubs]
    own = np.vstack([parts.body.vertices, parts.rear.vertices, *wheels])
    world = lambda points: np.array([pose[0], pose[2], pose[1]]) + points @ np.array([right, up, ahead])
    seen, _ = cameras.on_screen(world(own), shot, 16 / 9)
    in_picture = (np.abs(seen[:, 0]) < 8 / 9 * 1.2) & (np.abs(seen[:, 1]) < 0.6) & (seen[:, 2] > 0)
    assert seen[in_picture, 2].min() > 1.2 * shot.near
    for wheel, side in zip(wheels, (-1, 1)):  # both front wheels whole, each on its own side
        points, _ = cameras.on_screen(world(wheel), shot, 16 / 9)
        assert (points[:, 0] * side > 0).all() and (np.abs(points[:, 0]) < 8 / 9).all() and (np.abs(points[:, 1]) < 0.5).all()
    nose, _ = cameras.on_screen(world(np.array([[0.0, 0.4, 2.5]])), shot, 16 / 9)
    assert abs(nose[0, 0]) < 1e-6 and -0.5 < nose[0, 1] < 0.1


def test_a_click_picks_the_nearest_car_under_it_and_none_beside_or_behind():
    points = np.array([[0.0, 0.0, 40.0], [0.01, 0.0, 12.0], [0.5, 0.2, 30.0], [0.0, 0.0, -5.0]])
    assert cameras.picked(points, (0.0, 0.0), 1.0) == 1
    assert cameras.picked(points, (0.5, 0.21), 1.0) == 2
    assert cameras.picked(points, (-0.6, 0.3), 1.0) is None


def test_the_trackside_camera_looks_at_the_car():
    spot = np.array([40.0, 12.0, -15.0])
    shot = looking(spot, np.array([10.0, 3.6, 20.0]), 30.0)
    seen, _ = cameras.on_screen(np.array([[10.0, 3.6, 20.0]]), shot, 16 / 9)
    assert np.allclose(seen[0, :2], 0, atol=1e-6) and shot.position == tuple(spot)


def test_the_air_is_brightest_where_the_followed_car_uses_it():
    from f1sim.viewer.slipstream import FAINT, car_ahead, opacity
    s = np.array([100.0, 130.0, 4990.0, 600.0])
    everyone = np.ones(4, dtype=bool)
    assert car_ahead(s, 0, 5000.0, everyone) == 1 and car_ahead(s, 2, 5000.0, everyone) == 0  # across the line
    assert car_ahead(s, 3, 5000.0, everyone) is None
    shown = opacity(np.array([80.0, 80.0, 10.0, 80.0]), np.array([0.0, 30.0, 50.0, 900.0]), 1, 0)
    assert shown[0] == 0 and shown[1] > 1.5 * FAINT and shown[2] == 0 and shown[3] == 0


def test_a_gamepad_steers_left_with_the_stick_to_the_left():
    from collections import defaultdict
    from f1sim.viewer.driving import gamepad_axes, keys_held
    held = defaultdict(float)
    assert gamepad_axes(held) is None and keys_held(held) == set()
    assert keys_held(defaultdict(float, {"up arrow": 1, "a": 1})) == {"throttle", "left"}
    held.update({"gamepad left stick x": 0.05})  # a stick that does not rest at zero
    assert gamepad_axes(held) is None
    held.update({"gamepad left stick x": -0.5, "gamepad right trigger": 0.8, "gamepad left trigger": 0.1})
    assert gamepad_axes(held) == pytest.approx((0.5, 0.7))
