"""Keys, track map and steering wheel of the race window: what can be checked without opening it."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.track.road import load_road
from f1sim.car.params import CARS
from f1sim.viewer.car_panel import CAR_H, WHOLE, WIDTH, faults
from f1sim.viewer.car_picture import KEPT, PARTS, car_picture, tyre_at
from f1sim.viewer import driving, keys, track_map
from f1sim.viewer.cockpit import LIGHTS, SHIFT_RPM, flag_lamp, lights_lit, wheel_turn
from f1sim.viewer.key_help import share_out
from f1sim.viewer.style import SCREEN_H


class Anything:
    """Notes what is called on it."""

    def __init__(self, calls, name=""):
        self._calls, self._name = calls, name

    def __getattr__(self, name):
        return Anything(self._calls, f"{self._name}.{name}")

    def __call__(self, *args):
        self._calls.append(self._name)


def window(player=None, race=True, season=None):
    session = SimpleNamespace(take_over=1, pit_request=1, next_help=1, season=season) if race else SimpleNamespace()
    calls = []
    view = Anything(calls)
    view.__dict__.update(session=session, player=player)
    return view, calls


def test_no_key_is_used_twice():
    codes = [code for key in keys.KEYS for code in key.codes]
    assert len(codes) == len(set(codes))


def test_every_listed_key_does_something_and_every_key_that_does_is_listed():
    view, calls = window(player=0)
    names = [name for rows in keys.listed(view).values() for name, _ in rows]
    for key in keys.KEYS:
        assert key.when(view) == (key.name in names)
        for code in key.codes if key.press else ():
            calls.clear()
            assert keys.press(view, code) and calls, code
    unpressed = {code for key in keys.KEYS if key.press is None for code in key.codes}
    held = {code for codes in driving.KEYS.values() for code in codes} | {driving.STICK, driving.GAS_PEDAL, driving.BRAKE_PEDAL}
    assert unpressed == held | {"f11"}      # f11 belongs to ursina's window


def test_the_window_has_everything_that_the_keys_ask_of_it():
    from f1sim.viewer.hud import Hud
    from f1sim.viewer.race import RaceView
    from f1sim.viewer.session import Playback
    view, calls = window(player=0)
    owners = {"hud": Hud, "play": Playback}
    for key in keys.KEYS:
        if key.press:
            key.press(view, key.codes[0])
    for call in calls:
        *owner, method = call.strip(".").split(".")
        assert hasattr(owners[owner[0]] if owner else RaceView, method), call


def test_keys_that_make_no_sense_are_neither_listed_nor_pressed():
    watching, calls = window()
    listed = str(keys.listed(watching))
    assert "throttle" not in listed and "new tyres" not in listed and "drive the car you follow" in listed
    assert not keys.press(watching, "b") and not calls
    alone, _ = window(player=0, race=False)
    assert "steer left" in str(keys.listed(alone)) and "weather" not in str(keys.listed(alone)) and "gamepad" not in str(keys.listed(alone))
    season, _ = window(season=object())
    assert not keys.works(season, "m") and keys.works(watching, "m")
    assert not keys.press(watching, "x")


def test_a_wrong_key_does_no_harm_while_somebody_drives():
    view, calls = window(player=0)
    view.session.at_the_wheel = True
    for code in ("tab", "q", ",", "."):
        assert not keys.press(view, code) and not calls
    assert keys.press(view, "r") and calls == [".ask_restart"]
    view.session.at_the_wheel = False     # past the flag
    assert keys.works(view, "tab") and keys.works(view, "q")


def test_the_hint_for_a_driver_names_real_keys():
    view, _ = window(player=0)
    assert ("E", "battery mode") in keys.driving_keys(view) and ("B", "new tyres") in keys.driving_keys(view)
    assert "B" not in dict(keys.driving_keys(window(player=0, race=False)[0]))


def test_the_car_panel_names_what_is_broken_the_worst_first():
    damage = SimpleNamespace(nose=np.array([0.0, 0.3]), nose_side=np.array([0.0, 0.25]), floor=np.array([0.02, 0.0]),
                             suspension=np.array([[1, 1, 1, 1], [1, 1, 1, 0.2]]), failed=np.array([[False] * 4, [False, True, False, False]]))
    trouble = SimpleNamespace(damage=damage, flat_wheels=np.array([[False] * 4, [False, True, False, False]]))
    assert faults(trouble, 0) == []
    assert [fault.words for fault in faults(trouble, 1)] == ["Front right tyre flat", "Gearbox failed", "Rear right suspension 80%",
                                                             "Front wing left 55%", "Front wing right 5%"]
    assert {fault.part for fault in faults(trouble, 1)} <= set(PARTS)
    assert faults(SimpleNamespace(damage=None), 0) == []


def test_the_drawn_car_colours_a_broken_part_where_it_is_and_fits_its_place():
    size, whole = (WIDTH, CAR_H), {part: WHOLE for part in PARTS}
    picture = lambda **broken: np.asarray(car_picture(whole | broken, size, WHOLE)).astype(int)
    sound = picture()
    assert sound[[0, -1]][..., 3].max() == sound[:, [0, -1]][..., 3].max() == 0       # nothing is cut off
    for corner in ("fl", "fr", "rl", "rr"):
        x, y = tyre_at(corner)
        assert (x < 0) == (corner[1] == "l") and (y < 0) == (corner[0] == "f")
        seen = picture(**{f"tyre_{corner}": (1.0, 0.2, 0.2, 1.0)})[round((size[1] / 2 + y) * KEPT), round((size[0] / 2 + x + 4) * KEPT)]
        assert seen[0] > 2 * seen[1] and seen[3] == 255


@pytest.mark.parametrize("now, lamp", [({}, ""), ({"flag": 1.0}, "yellow"), ({"race_control": 3.0}, "yellow"), ({"race_control": 6.0, "flag": 1.0}, "red"),
                                       ({"blue_flag": 1.0}, "blue"), ({"blue_flag": 1.0, "flag": 2.0}, "yellow")])
def test_the_flag_lamps_of_the_wheel_show_what_the_marshals_show(now, lamp):
    assert flag_lamp(now) == lamp


def test_the_list_of_keys_is_shared_out_over_two_columns():
    rows = {"a": [1] * 9, "b": [1] * 6, "c": [1] * 4, "d": [1] * 8, "e": [1] * 6}
    assert share_out(rows) == [["a", "b"], ["c", "d", "e"]]


@pytest.mark.parametrize("name", ["Spielberg", "Baku", "Monaco", "Suzuka"])
def test_a_map_fills_its_place_without_leaving_it_or_mirroring_the_circuit(name):
    points = load_road(name, CARS["f1-2025"]).track.centre
    placed = track_map.fit(points, 20, 40, 400, 270)
    drawn = placed(points)
    low, high = drawn.min(axis=0), drawn.max(axis=0)
    assert (low >= (19.99, 39.99)).all() and (high <= (420.01, 310.01)).all()
    assert (high[0] - low[0] > 399) or (high[1] - low[1] > 269)
    area = lambda p: np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    assert np.sign(area(drawn * (1, -1))) == np.sign(area(points))      # y points down on the screen


def test_the_map_finds_a_place_that_covers_nothing():
    wide, foot = 1920.0, (510.0, 932.0)
    x, y, height = track_map.room(wide, 702.0, False, foot)
    assert x + track_map.WIDTH < foot[0] and y > 702 and y + height <= SCREEN_H - 32
    x, y, height = track_map.room(1440.0, 580.0, False, (270.0, 932.0))     # a narrow window: above the driver's panel
    assert y > 580 and y + height < 932
    x, y, height = track_map.room(wide, 1000.0, False, foot)               # a tall tower: at the right
    assert x >= wide - foot[0] and y + height <= SCREEN_H - 32
    assert track_map.room(wide, 1000.0, True, foot) is None                # unless the telemetry is there


def test_the_wheel_turns_with_the_driver_and_the_lights_come_on_before_the_change():
    assert wheel_turn(0.0) == 0 and wheel_turn(0.1) == pytest.approx(-math.degrees(1.0))   # to the left is anticlockwise
    assert wheel_turn(-1.0) == 200
    lit = [lights_lit(rpm) for rpm in (4000, 9500, 10600, SHIFT_RPM, 12500)]
    assert lit[0] == lit[1] == 0 and 0 < lit[2] < LIGHTS and lit[3] == lit[4] == LIGHTS
