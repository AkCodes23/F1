"""The race window's third dimension put together, off-screen: cameras, safety car, quality, and that a picture changes nothing."""
import subprocess
import sys

import pytest

pytest.importorskip("ursina")

START = """
import numpy as np
from ursina import application, scene
from f1sim.viewer import cameras, quality, stage
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.race import RaceView, open_window
app = open_window("test", offscreen=True)

def race(track="Spielberg", cars=4, **more):
    view = RaceView(RaceSession(track, cars=cars, laps=3, seed=1, **more), "", "")
    view.ignore = True
    return view

def picture(steps=2):
    for _ in range(steps):
        app.step()
    shot = app.win.getScreenshot()
    return np.frombuffer(shot.getRamImageAs("RGB"), np.uint8).reshape(shot.getYSize(), shot.getXSize(), 3)[::-1].astype(int)
"""
CAMERAS = START + """
view = race()
while view.session.race.t < 6:
    view.advance(0.05)
view.follow(1)
seen, eyes = [], {}
for _ in cameras.VIEWS:                 # one key goes through all of them and round
    seen.append(view.view)
    view.advance(0.05)
    eyes[view.view] = np.array(view.shot.position)
    view.input("c")
assert sorted(seen) == sorted(cameras.VIEWS) and view.view == seen[0], seen
car = view.now[1]
away = {n: np.linalg.norm(e - (car[0], car[2], car[1])) for n, e in eyes.items()}
assert away["onboard"] < 6 and away["chase"] < 25 and away["helicopter"] > 45, away

view.set_view("trackside")              # it cuts from tower to tower, and each stands still
towers, places = set(), {}
for _ in range(500):
    view.advance(0.05)
    k = view.stage.operator.camera
    towers.add(k)
    assert places.setdefault(k, view.shot.position) == view.shot.position
    to = np.array([view.now[1, 0], view.now[1, 2], view.now[1, 1]]) - view.shot.position
assert len(towers) >= 4, towers
view.follow(2)                          # another car, at once
view.advance(0.05)
assert view.stage.operator.camera == view.stage.operator.cameras.at(view.sim.s[2])
"""
SAFETY = START + """
from f1sim.race.control import GREEN, SAFETY_CAR
view = race()
while view.session.race.t < 8:
    view.advance(0.05)
car, control = view.stage.safety_car, view.session.control
assert car.pose is None and not car.model.enabled and control.state == GREEN
control._send_safety_car(view.session.race.distance)
came_from, last = control.safety_car_s, None
control._plan_return = lambda *a: None      # keep it out for the test
for _ in range(60):
    view.advance(0.05)
    assert control.state == SAFETY_CAR and car.model.enabled and car.lights_on
    s, track = control.safety_car_s, view.track
    d = np.hypot(*(track.centre - car.pose[:2]).T)
    i = int(d.argmin())
    gap = (track.s[i] - s + track.length / 2) % track.length - track.length / 2
    assert d[i] < max(track.w_left[i], track.w_right[i]) and abs(gap) < 8, (d[i], gap)
    lateral = (car.pose[:2] - track.centre[i]) @ track.normal[i]
    assert abs(car.pose[2] - np.interp(s, track.s, view.height, period=track.length) - lateral * view.tilt[i]) < 0.3
control._bring_in()
view.advance(0.05)
assert not car.lights_on and car.model.enabled       # still seen on its way into the pits, its lights out
for _ in range(400):
    view.advance(0.05)
assert car.pose is None and not car.model.enabled
"""
QUALITY = START + """
quality.choose("high")
view = race()
while view.session.race.t < 5:
    view.session.step()
view.before = view.now = view._snapshot()
view.advance(0.05)
buffers = lambda: app.graphicsEngine.getNumWindows()
best, full = picture(), buffers()
assert full >= 3 and best.std() > 20, (full, best.std())                # shadows, sun and lens, and not an empty picture
seen = []
for _ in quality.LEVELS:
    view.input("q")
    view.advance(0.0)
    assert picture().std() > 20
    seen.append((view.stage.level.name, buffers()))
assert [n for n, _ in seen] == ["low", "medium", "high"] and seen[0][1] == 1 and seen[2][1] == full, seen
assert quality.current().name == "high"
for name in ("Monza", "Spielberg", "Monza"):         # and circuits leave no maps behind
    view.change_track(name)
    view.advance(0.05)
    picture()
    assert buffers() == full and len(scene.findAllMatches("**/particles")) == 1
"""
UNTOUCHED = START + """
import random
plain = RaceSession("Spielberg", cars=6, laps=3, seed=1)
view = race(cars=6)
view.play.real_time()
state = lambda s: [np.copy(getattr(s.sim, n)) for n in ("x", "y", "v", "heading", "s", "lateral", "steer")]
steps, step = [0], view.session.step
def counted(*a):
    steps[0] += 1
    return step(*a)
view.session.step = counted
for k in range(400):
    if k % 40 == 0:
        view.input("c")
    view.advance(0.05)
    if k % 100 == 50:
        view.input("q")
        app.step()
for _ in range(steps[0]):
    plain.step()
assert steps[0] > 300 and plain.race.t > 5
for a, b in zip(state(plain), state(view.session)):
    assert np.array_equal(a, b)
"""
SHADOWS = START + """
view = race()
view.advance(0.05)
picture()
view.now[:, 0] += 3.0                               # the cars and the camera move: their shadows are there in the same picture
view.before = view.now
view.draw(1.0, 0.0)
assert np.array_equal(picture(1), picture(1))
"""
NIGHT = START + """
view = race("Singapore")
view.advance(0.05)
from f1sim.viewer import scene_light
assert scene_light.shining().night and view.stage._sun is None
view.set_view("chase")
view.advance(0.05)
seen = picture()
assert np.median(seen[:60].sum(axis=2)) < 200 < seen[-200:, 200:-200].sum(axis=2).mean() + 60, (np.median(seen[:60].sum(axis=2)), seen[-200:].mean())
"""


@pytest.mark.parametrize("script", [CAMERAS, SAFETY, QUALITY, UNTOUCHED, SHADOWS, NIGHT],
                         ids=["cameras", "safety car", "quality", "simulation untouched", "shadows", "night"])
def test_in_the_window(script):
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=500)
    assert done.returncode == 0, done.stderr[-2500:]
