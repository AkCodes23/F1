"""Rain in the race window: what is drawn follows the simulated water, and a dry race is drawn as before."""
import subprocess
import sys

import numpy as np
import pytest

from f1sim.sim.weather import CELL_M, HALF_LANES, LANE_M

pytest.importorskip("ursina")


def test_the_picture_reads_the_water_of_the_lane_that_the_simulation_means():
    from f1sim.viewer.wet_road import DEEPEST_MM, encoded, place_on_map
    length, cells = 4318.0, int(4318.0 // CELL_M)
    water = np.zeros((cells, 2 * HALF_LANES))
    for s, lateral in ((1234.0, 3.3), (4317.0, -5.2), (2.0, 0.1), (700.0, -11.9)):
        cell, lane = int(s / length * cells), int(np.floor(lateral / LANE_M)) + HALF_LANES  # as in _feel_patch
        water[:] = 0
        water[cell, lane] = DEEPEST_MM
        u, v = place_on_map(np.array([s]), np.array([lateral]), length)[0]
        picture = np.frombuffer(encoded(water), np.uint8).reshape(2 * HALF_LANES, cells)  # rows upwards, as Panda keeps them
        assert picture[int(v * 2 * HALF_LANES), int(u * cells)] == 255
        assert np.count_nonzero(picture) == 1


def test_small_depths_stay_apart_on_the_map():
    from f1sim.viewer.wet_road import encoded
    shades = np.frombuffer(encoded(np.array([[0.0, 0.02, 0.05, 0.2, 0.3, 1.0, 1.1, 99.0]])), np.uint8).astype(int)
    assert shades[0] == 0 and shades[-1] == 255 and (np.diff(shades) >= 5).all()


def test_more_rain_means_more_drops_shorter_sight_and_less_light():
    from f1sim.viewer.rain import daylight, drops, overcast, sight_m
    rain = np.array([0.0, 0.5, 2.0, 8.0, 25.0])
    assert drops(0.0) == 0 and (np.diff([drops(r) for r in rain]) > 0).all() and drops(200.0) == 1
    assert (np.diff([sight_m(r) for r in rain]) < 0).all()
    cover = [overcast(r, 0.0) for r in rain]
    assert cover[0] == 0 and (np.diff(cover) >= 0).all() and cover[-1] == 1
    assert 0 < overcast(0.0, 0.5) < 0.7  # it has stopped, the road is still wet
    assert daylight(0.0, 0.0) == 1 and daylight(1.0, 25.0) < daylight(1.0, 2.0) < 1


def test_spray_needs_speed_and_water():
    from f1sim.viewer.spray import strength
    made = strength(np.array([0.0, 80.0, 80.0, 80.0, 30.0]), np.array([1.0, 0.0, 0.1, 1.0, 1.0]))
    assert made[0] == 0 and made[1] == 0 and 0 < made[2] < made[3] <= 1 and 0 < made[4] < made[3]


WINDOW = """
import numpy as np
from ursina import scene
from f1sim.sim.weather import Weather
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer import scene_light
from f1sim.viewer.race import RaceView, open_window
app = open_window("test", offscreen=True)

def race(**weather):
    view = RaceView(RaceSession("Spielberg", cars=4, laps=3, weather=Weather(**weather)), "", "")
    view.ignore = True
    while view.session.race.t < 0:  # the lights are on: nobody moves, so there is no spray
        view.session.step()
    return view

def picture():
    for _ in range(2):  # the maps of shadows are there from the second frame
        app.step()
    shot = app.win.getScreenshot()
    return np.frombuffer(shot.getRamImageAs("RGB"), np.uint8).reshape(shot.getYSize(), shot.getXSize(), 3).astype(int)

def advance(view, steps=10):
    for _ in range(steps):
        view.advance(0.05)
"""
DRY = WINDOW + """
view = race()
advance(view)
assert view.rain.parts is None and scene_light.cover() == 0
plain = scene.findAllMatches("**").getNumPaths()
view.draw(1.0, 0.0)
before = picture()
view.rain.draw = lambda *_: None      # as if there were no rain in the program
view.draw(1.0, 0.0)
assert (np.abs(before - picture()).max(axis=2) > 0).sum() < 20  # the card itself is off by a pixel or two
assert scene.findAllMatches("**").getNumPaths() == plain
"""
WET = WINDOW + """
view = race(rain=20, water=1.0)
entities, nodes = len(scene.entities), scene.findAllMatches("**").getNumPaths()
advance(view, 80)
rain = view.rain
assert rain.parts is not None and scene_light.cover() == 1
assert len(scene.entities) == entities
assert not rain.parts.spray.path.isHidden()
assert rain.parts.road.updates <= 80 * 0.05 * 4 + 2

# a dry road does not look like a wet one
sky = rain.sky
sky.water[:] = 1.0
rain.parts.road.refresh(sky.water[0])
wet = picture()
sky.water[:] = 0.0
rain.parts.road.refresh(sky.water[0])
assert (np.abs(wet - picture()).max(axis=2) > 12).mean() > 0.03

# it dries up: everything goes, and comes back with the next rain
sky.change(rain=0)
sky.water[:] = 0
for _ in range(400):
    rain.draw(view.now, 0.1)
assert scene_light.cover() == 0 and rain.parts.root.isHidden()
sky.change(rain=5)
for _ in range(20):
    rain.draw(view.now, 0.1)
assert scene_light.cover() > 0 and not rain.parts.root.isHidden()

# another circuit: nothing left behind, nothing twice
view.change_track("Monza")
advance(view, 2)
app.step()  # the library strikes destroyed things off its list when it draws
first = scene.findAllMatches("**").getNumPaths(), len(scene.entities)
assert view.rain is not rain and len(scene.findAllMatches("**/rain")) == 1
view.change_track("Spielberg"); advance(view, 2)
view.change_track("Monza"); advance(view, 2)
app.step()
assert (scene.findAllMatches("**").getNumPaths(), len(scene.entities)) == first
"""
LATER = WINDOW + """
view = race()
advance(view, 4)
view.rain.sky.change(rain=10)  # a shower in a race that began dry
advance(view, 30)
assert view.rain.parts is not None and len(scene.findAllMatches("**/rain")) == 1
view.change_track("Monza")     # whose race starts dry again: the session keeps its first weather
advance(view, 4)
assert view.rain.parts is None and scene_light.cover() == 0 and not len(scene.findAllMatches("**/rain"))
"""


@pytest.mark.parametrize("script", [DRY, WET, LATER], ids=["dry", "wet", "later"])
def test_in_the_window(script):
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2500:]
