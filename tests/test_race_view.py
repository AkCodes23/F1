"""The race window put together, off-screen, each in a process of its own (Ursina allows one app per process)."""
import subprocess
import sys

import pytest

pytest.importorskip("ursina")

TOWER = """
import numpy as np
from f1sim.viewer.race import HumanSession, RaceView, WatchSession, open_window
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.widgets import screen_width

def middle(view, panel, key):
    x, y, w, h = panel.regions[key][0]
    return (panel.x + x + w / 2 - screen_width() / 2) / 1080, 0.5 - (panel.y + y + h / 2) / 1080

app = open_window("test", offscreen=True)
"""
RACE = TOWER + """
from f1sim.viewer import cameras
view = RaceView(RaceSession("Spielberg", cars=8, laps=3), "", "")
while view.session.race.t < 0:  # the lights are on
    view.session.step()
view.ignore = True
for _ in range(60):
    view.advance(0.05)
assert not view.guides.enabled and not view.pit_wall.visible and view.view == "chase"

other = view.hud.rows[3].car
view.click(*middle(view, view.hud.tower, f"car {other}"))
assert view.followed == other and view.view == "onboard"

# a car leaning on a banked climb stands as cameras.py says, and the onboard camera sits square on it
from panda3d.core import Point2, Point3
from ursina import camera, scene
pose = view.now.copy()
pose[other, 4:6] = 0.10, -0.12
view.before = view.now = pose
view.draw(1.0, 0.05)
for axis, unit in zip(cameras.car_axes(*pose[other, 3:6]), np.eye(3)):
    drawn = scene.getRelativeVector(view.cars[other], tuple(unit))
    assert np.allclose(tuple(drawn), axis, atol=0.02), (tuple(drawn), axis)

def check_projection(places):
    # cameras.on_screen puts points where the graphics library draws them
    points, _ = cameras.on_screen(places, view.shot, 16 / 9)
    for place, point in zip(places, points):
        seen = Point2()
        if point[2] > 1:
            app.camLens.project(app.cam.getRelativePoint(scene, Point3(*map(float, place))), seen)
            assert abs(seen[0] * 8 / 9 - point[0]) < 0.01 and abs(seen[1] / 2 - point[1]) < 0.01, (seen, point)
    return points

nose = scene.getRelativePoint(view.cars[other], (0, 0.4, 2.5))
assert abs(check_projection(np.array([tuple(nose)]))[0, 0]) < 0.01

# a click on a car in the picture: from behind the followed one, its neighbours are in sight
view.before = view.now = view._snapshot()
view.set_view("chase")
view.advance(0.05)
points = check_projection(np.column_stack([view.now[:, 0], view.now[:, 2] + 0.5, view.now[:, 1]]))
inside = [c for c in range(8) if points[c, 2] > 1 and abs(points[c, 0]) < 0.4 and abs(points[c, 1]) < 0.3]
clear = lambda c: min([np.hypot(*(points[c, :2] - points[o, :2])) for o in range(8) if 0 < points[o, 2] < points[c, 2]], default=9.0)
target = max((c for c in inside if c != view.followed), key=clear)  # the one that nothing nearer covers
view.click(*points[target, :2])
assert view.view == "onboard" and view.followed == target

view.input("c")
assert view.view == "chase"
view.click(*middle(view, view.hud.bar, "trackside"))
assert view.view == "trackside"
view.input("0")
assert view.pit_wall.visible and view.pit_wall.page.title == "Race control"
view.click(*middle(view, view.pit_wall, "tab 2"))
assert view.pit_wall.page.title == view.pit_wall.pages[2].title
for page in view.pit_wall.pages:
    view.input("p")
    view.advance(0.05)
    assert view.pit_wall.y + view.pit_wall.size[1] <= 1080
view.input("h")
assert view.hud.help.visible
view.input("escape")
assert not view.hud.help.visible
view.input("tab")
rows = [row.car for row in view.hud.rows]
assert rows.index(view.followed) == (rows.index(target) + 1) % 8

# front wheels turn to the side the car is steered to
model = view.cars[0]
view.sim.steer[0] = 0.2
view.now = view._snapshot()
view.draw(1.0, 0.05)
ahead = model.getRelativeVector(model.fronts[0], (0, 0, 1))
assert ahead[0] < -0.1, ahead  # x is to the right, + steers to the left

view.input("r")
view.advance(0.05)
assert view.session.sim is view.sim
view.change_track("Monza")
view.advance(0.05)
assert view.pit_wall.visible and view.view == "trackside"
app.step()
"""
DRIVE = TOWER + """
from ursina import held_keys
session = RaceSession("Spielberg", cars=7, laps=3, player=True)
view = RaceView(session, "", "")
view.ignore = True
me = session.player
view.advance(0.05)
assert view.followed == me and view.view == "chase" and view.hud.keys.visible and "Box" in view.hud.bar.regions
assert next(r.name for r in view.hud.rows if r.car == me) == "You"
while session.race.t < 0:  # the lights are on
    view.advance(0.05)
held_keys["w"] = 1
for _ in range(80):
    view.advance(0.05)
held_keys["w"] = 0
assert view.sim.v[me] > 20
held_keys["gamepad left trigger"] = 1.0
before = view.sim.v[me]
for _ in range(10):
    view.advance(0.05)
assert view.sim.v[me] < before - 5
held_keys["gamepad left trigger"] = 0
view.input("b")
assert session.player_called
view.click(*middle(view, view.hud.bar, "Box"))
assert not session.player_called
held_keys["a"] = 1
view.hud.advance(0.05)
assert view.hud.keys.held == {"left"} and not view.hud.keys.caps["left"].isHidden() and view.hud.keys.caps["brake"].isHidden()
held_keys["a"] = 0
view.input("t")       # the telemetry takes the place of the car and the keys
view.hud.advance(0.05)
assert not view.hud.keys.visible and not view.hud.car.visible
view.input("t")

# damage and penalties are on the screen, and gone once they are served
damage, book = session.race.trouble, session.control.penalties
damage.damage.nose[me] = 0.6
damage._pressures.puncture(me, 2)
book.give(me, "5 s", "causing a collision")
view.advance(0.05)
view.hud.refresh(force=True)
from f1sim.viewer import style
hud, row = view.hud, next(r for r in view.hud.rows if r.car == me)
assert hud.car.lights["tyre_rl"] == hud.car.lights["wing_left"] == style.RED and hud.car.lights["tyre_rr"] == hud.car.lights["floor"] != style.RED
assert hud.car.lines[0].text == "Rear left tyre flat" and row.flat == ("rl",) and hud.cockpit.tyre_texts[2][0].text == "FLAT"
assert row.penalty == "+5s" and "causing a collision" in hud.cockpit.note.text and "FOR YOU" in hud.banner._said[1]
book.seconds[me] = 0
hud.refresh(force=True)
assert hud.cockpit.note.text == "" and next(r for r in hud.rows if r.car == me).penalty == ""

# the display of the steering wheel says what the telemetry of the car says
now = session.telemetry.latest(me)
assert hud.cockpit.balance.text == f"{now['brake_bias']:.1f}" and hud.cockpit.charge.text == f"{now['ers_charge']:.0f}%"
assert hud.cockpit.lap.text == f"L {max(int(now['lap']), 1)}/3" and hud.cockpit.place.text == f"P {row.place}"
"""
TAKE = TOWER + """
from ursina import held_keys
session = RaceSession("Spielberg", cars=6, laps=3)
view = RaceView(session, "", "")
view.ignore = True
while session.race.t < 4:  # past the lights, and rolling
    view.advance(0.05)
assert view.player is None and "Drive" in view.hud.bar.regions and "Box" not in view.hud.bar.regions
view.play.faster()
view.follow(3)
view.set_view("helicopter")
view.input("g")
assert view.view == "chase" and session.waits_for_player  # a place to drive from, and its driver holds the car until a key is pressed
assert view.player == session.player == 3 and view.play.rate == 1 and "Box" in view.hud.bar.regions
assert view.hud._words(next(r for r in view.hud.rows if r.car == 3)).endswith("press a driving key")
view.advance(0.05)
assert "it is yours" in view.hud.hint._text
view.input("j")
view.input("j")
assert session.help_level == "raw"
view.input("x")
assert session.sensitivity == 4 and "4 of 5" in view.hud.loading._text
held_keys["s"] = 1
for _ in range(12):
    view.advance(0.05)
held_keys["s"] = 0
assert session.sim.last_pedal[3] == -1 and not view.hud.hint.visible and view.hud.keys.visible
view.input("enter")
view.advance(0.05)   # paused: the hint says so
view.hud.say("a long answer to a key that somebody pressed just now")
view.advance(0.05)
for notice in (view.hud.hint, view.hud.loading):  # beside the standings, and inside the window
    assert notice.x - notice._wide / 2 > view.hud.tower.x + view.hud.tower.size[0]
    assert notice.x + notice._wide / 2 < screen_width()
view.input("enter")
assert view.hud._words(next(r for r in view.hud.rows if r.car == 3)).endswith("you are driving, help raw")
view.input("h")
assert view.hud.help.visible
view.input("h")
view.input("tab")
view.input("q")
view.input(".")
assert view.followed == 3 and view.stage.level.name == "medium" and session.sim.names[0] == "Spielberg"
for _ in range(3):
    view.input("c")
    assert view.view in ("onboard", "chase")
race = session.race
view.input("r")
assert session.race is race and "again" in view.hud.loading._text  # asks first
view.input("enter")
t = race.t
view.advance(0.05)
assert race.t == t and view.hud.hint._text.startswith("Paused")
view.input("enter")
view.advance(0.05)
assert race.t > t
view.follow(4)
other = view.followed
view.input("g")  # straight from one car to another
assert session.player == other != 3
view.click(*middle(view, view.hud.bar, "Drive"))
assert session.player is None and "Box" not in view.hud.bar.regions
view.advance(0.05)
assert not view.hud.hint.visible and view.hud.keys is None
session.race.out[2] = True
view.follow(2)
view.input("g")
assert session.player is None and view.hud.loading.visible  # says why
app.step()
"""
EMPTY = """
import math
from types import SimpleNamespace
from panda3d.core import NodePath
from f1sim.viewer.race import open_window
from f1sim.viewer.widgets import Label
app = open_window("test", offscreen=True)
label = Label(NodePath("page"), 10, 20, text="18.0 kg", width=60)
real, garbage = label.node, float("-inf")
label.node = SimpleNamespace(setText=real.setText, getWidth=lambda: real.getWidth() if real.getText() else garbage)
label.set("")
assert all(map(math.isfinite, (*label.path.getPos(), *label.path.getScale()))), (label.path.getPos(), label.path.getScale())
assert label.drawn_width == 0
"""
PLAIN = TOWER + """
coast = lambda obs: np.tile([0.0, 0.5], (len(obs), 1))
for session in (HumanSession("Monza", "f1", [("Expert", coast)]), WatchSession("Monza", [("10k steps", coast), ("Best", coast)])):
    view = RaceView(session, "", "")
    view.ignore = True
    for _ in range(20):
        view.advance(0.05)
    for key in ("t", "c", "c", "c", "tab", "l", "h", "b", "r"):
        view.input(key)
        view.advance(0.05)
    view.click(*middle(view, view.hud.tower, "car 1"))
    assert view.followed == 1 and view.view == "onboard"
    app.step()
    view._clear()
"""


def run(script):
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2500:]


def test_clicks_keys_and_views_in_a_race():
    run(RACE)


def test_you_can_drive_in_the_race_with_keys_and_a_gamepad():
    run(DRIVE)


def test_you_can_take_over_the_car_you_follow_and_give_it_back(monkeypatch, tmp_path):
    monkeypatch.setenv("F1SIM_SETTINGS", str(tmp_path / "viewer.json"))
    run(TAKE)
    assert '"driving_help": "raw"' in (tmp_path / "viewer.json").read_text()
    assert '"steering_sensitivity": 4' in (tmp_path / "viewer.json").read_text()


def test_an_empty_text_has_a_finite_place():
    """The library gives no reliable width for one: it once put labels at infinity, and the next frame failed."""
    run(EMPTY)


def test_sessions_that_are_not_races_get_the_same_interface():
    run(PLAIN)


PANELS = TOWER + """
import hashlib
from f1sim.race.control import SAFETY_CAR
sessions = [RaceSession("Spielberg", cars=5, laps=3, seed=3) for _ in range(2)]
view = RaceView(sessions[0], "", "")
view.ignore = True
for _ in range(40):
    view.advance(0.05)
hud = view.hud

# every car has a dot where it is on the circuit, inside the map
assert hud.map.visible and all(hud.map.dots)
low, high = np.array([0, 0]), np.array(hud.map.size)
for dot, place in zip(hud.map.dots, hud.map.fit(view.now[:, :2])):
    assert np.allclose((dot.getX(), -dot.getY()), place, atol=2.0) and (place > low).all() and (place < high).all()
assert hud.map.safety.isHidden()
sessions[0].control._send_safety_car(sessions[0].race.distance)
hud.map.advance()
assert sessions[0].control.state == SAFETY_CAR and not hud.map.safety.isHidden()
sessions[0].control.state = 0
view.input("o")
view.advance(0.05)
assert not hud.map.visible
view.input("o")

# from on board there is a steering wheel, which turns with the front wheels: to the left is anticlockwise
assert hud.driver.visible and not hud.cockpit.visible
while view.view != "onboard":
    view.input("c")
view.advance(0.05)
assert view.view == "onboard" and hud.cockpit.visible and not hud.driver.visible
view.before = view.now = view._snapshot()
view.now[view.followed, 6] = view.before[view.followed, 6] = 0.1
hud.advance(0.05)
assert abs(hud.cockpit.wheel.getR() + 57.3) < 0.2
shown = view.session.telemetry.latest(view.followed)
assert hud.cockpit.gear.text == f"{shown['gear']:.0f}" and hud.cockpit.speed.text == f"{shown['speed']:.0f}"
view.input("i")
view.advance(0.05)
assert hud.driver.visible and hud.driver.gear.text == hud.cockpit.gear.text

# one large panel at a time, and Esc closes it; without a season file the panel says how to begin
view.input("y")
assert hud.season.visible
view.input("h")
assert hud.help.visible and not hud.season.visible
view.input("escape")
assert not hud.help.visible

# sound: keys work without a device
view.input("n")
assert view.sound.muted and hud.loading.visible
view.input("]")
assert not view.sound.muted

# all of it only looks: the same race without a window comes to the same place
state = lambda s: hashlib.sha1(np.column_stack([s.sim.x, s.sim.y, s.sim.v]).tobytes()).hexdigest()
plain = sessions[1]
fresh = RaceSession("Spielberg", cars=5, laps=3, seed=3)
again = RaceView(fresh, "", "")
again.ignore = True
for key in ("c", "t", "y", "y", "i", "o", "]"):
    again.input(key)
    for _ in range(20):
        again.advance(0.05)
        again.sound.listen(again, 0.05)
while plain.race.t < fresh.race.t - 1e-9:
    plain.step()
assert state(plain) == state(fresh)
app.step()
"""


def test_map_wheel_season_and_sound_follow_the_race_and_leave_it_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("F1SIM_SETTINGS", str(tmp_path / "viewer.json"))
    monkeypatch.chdir(tmp_path)     # without a season file
    run(PANELS)
