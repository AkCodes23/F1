"""The lights over the grid: their shape, when they are on, and what the window says of a start."""
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.race.full_race import full_race
from f1sim.race.grid import start_line, starting_grid
from f1sim.race.realism import Realism
from f1sim.race.starts import Starts
from f1sim.track.road import circuits, load_road
from f1sim.viewer import cameras
from f1sim.viewer.landscape import GANTRY_M, _gantry
from f1sim.viewer.pit_area import pit_area
from f1sim.viewer.start_lights import AFTER_S, COLUMNS, LAMP_R_M, lamp_panel, signal


def test_five_columns_face_the_grid_and_count_from_the_left():
    housing, reds = lamp_panel(np.array([100.0, 50.0]), np.array([1.0, 0.0]))
    assert len(reds) == COLUMNS == 5 and housing.vertices[:, 1].min() > 5.0        # cars and cranes pass below
    middles = np.array([red.vertices.mean(axis=0) for red in reds])
    assert (np.diff(middles[:, 2]) < 0).all()                                      # driving along +x, left is +y
    glass = housing.vertices[np.isclose(housing.colors[:, 0], 0.20)]
    assert all(red.vertices[:, 0].max() < glass[:, 0].min() for red in reds)       # before their dark glass, seen from the grid
    assert np.ptp(reds[0].vertices[:, 2]) == pytest.approx(2 * LAMP_R_M, rel=0.02)


def test_the_window_counts_the_lights_and_tells_the_reaction():
    race = full_race("Spielberg", 4, 3, realism=Realism(starts=True))
    race.starts = Starts(race)
    session = SimpleNamespace(race=race, labels=list("ABCD"), player=3)
    seen = []
    while race.t < AFTER_S + 0.2:
        seen.append((race.t, signal(session, 1), signal(session, 3)))
        race.step(race.starts.apply(np.tile([0.0, 1.0], (4, 1))))
    counts = [now[0] for _, now, _ in seen if now]
    assert [n for k, n in enumerate(counts) if not k or n != counts[k - 1]] == [1, 2, 3, 4, 5, 0]
    said = [now[1] for t, now, _ in seen if now and t > 0]
    assert said[0] == "Lights out" and said[-1] == f"B reacted in {race.starts.reaction[1]:.2f} s"
    assert {mine[1] for t, _, mine in seen if mine and t > 0} == {"Lights out"}    # a person's own reaction is not known
    assert seen[-1][1] is None
    race.starts.begin()                                                            # as after a red flag
    assert signal(session, 1) == (1, "")


def test_nothing_is_said_without_a_start():
    race = full_race("Spielberg", 2, 3, realism=Realism())
    assert signal(SimpleNamespace(race=race, labels=["A", "B"]), 0) is None and signal(SimpleNamespace(), 0) is None


@pytest.mark.parametrize("name", list(circuits(CARS["f1-2025-calibrated"])))
def test_the_lights_hang_before_the_grid_of_every_circuit(name):
    track = load_road(name, CARS["f1-2025-calibrated"]).track
    gantry, reds = _gantry(track, pit_area(track))
    grid = starting_grid(track)
    ahead = np.array([np.cos(grid.heading[0]), np.sin(grid.heading[0])])
    way = reds[2].vertices[:, [0, 2]].mean(axis=0) - (grid.x[0], grid.y[0])
    assert 26 < way @ ahead < 38 and np.hypot(*way) < 40                           # just before the car on pole
    feet = gantry.vertices[gantry.vertices[:, 1] < 0.1][:, [0, 2]]
    assert len(feet) and not any(track.project(*foot).on_track for foot in feet)


@pytest.mark.parametrize("shape", [4 / 3, 1.6, 16 / 9, 21 / 9, 32 / 9])
def test_no_panel_lies_over_the_lamps(shape):
    """From behind and on board every car on every grid. dp, from the top and from the middle of the window."""
    pytest.importorskip("ursina")
    from f1sim.viewer import style, tower
    from f1sim.viewer.controls import BAR_H, START_ASIDE
    from f1sim.viewer.terrain import drawn_height
    car = CARS["f1-2025-calibrated"]
    for name in circuits(car):
        road = load_road(name, car)
        track, grid, (height, _) = road.track, starting_grid(road.track), drawn_height(road)
        slope, tilt = np.gradient(height, track.length / len(track.s)), np.tan(road.bank)
        _, reds = _gantry(track, pit_area(track))
        lamps = np.vstack([red.vertices for red in reds])
        lamps = np.vstack([lamps, lamps + (0, 1.45, 0)])                           # the dark rows and the housing above them too
        lamps[:, 1] += np.interp((start_line(track) + GANTRY_M) % track.length, track.s, height, period=track.length)
        for c in range(len(grid.s)):
            level, climb, lean = (np.interp(grid.s[c], track.s, a, period=track.length) for a in (height, slope, tilt))
            pose = np.array([grid.x[c], grid.y[c], level + grid.lateral[c] * lean, grid.heading[c], climb, lean])
            for shot in (cameras.chase(pose, pose[3]), cameras.onboard(pose)):
                across, up, _ = (cameras.on_screen(lamps, cameras.for_window(shot, shape), shape)[0] * style.SCREEN_H).T
                where = name, c, shape
                assert style.SCREEN_H / 2 - up.max() > style.EDGE + BAR_H, where                         # below the buttons
                assert across.max() < START_ASIDE, where                                                 # left of the panel
                assert across.min() > style.EDGE + tower.WIDTH - shape * style.SCREEN_H / 2, where      # right of the tower


WINDOW = """
from f1sim.viewer.race import RaceView, open_window
from f1sim.viewer.grand_prix import RaceSession
app = open_window("test", offscreen=True)
view = RaceView(RaceSession("Spielberg", cars=2, laps=3), "", "")
view.ignore = True
starts, seen = view.session.race.starts, []
while view.session.race.t < 0.3:
    view.advance(0.05)
    lamps = [e.visible for e in view.stage._reds]
    assert len(lamps) == 5 and lamps == [k < starts.lights for k in range(5)], (view.session.race.t, lamps)
    assert view.hud.start.visible and not view.hud.banner.visible
    assert not view.hud.car.visible                       # the lamps hang where it is in a narrow window
    seen.append(sum(lamps))
assert set(seen) == {0, 1, 2, 3, 4, 5} and seen[-1] == 0
while view.session.race.t < 4:
    view.advance(0.05)
assert not view.hud.start.visible
"""


@pytest.mark.viewer
def test_lamps_and_panel_follow_the_start():
    pytest.importorskip("ursina")
    done = subprocess.run([sys.executable, "-c", WINDOW], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
