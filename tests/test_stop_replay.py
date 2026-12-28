"""Every stop is kept: as a line in a file, and as the picture of all cars round it, to be seen again."""
import csv
import subprocess
import sys

import numpy as np
import pytest

from f1sim.race.full_race import full_race
from f1sim.race.realism import Realism
from f1sim.race.stop_log import write_stops
from f1sim.viewer.stop_replay import AFTER_S, BEFORE_S, StopRecorder, crews_at_work


@pytest.fixture(scope="module")
def filmed():
    """A car through the lane, filmed at every step as the window does it."""
    race = full_race("Spielberg", 3, 9, seed=3, realism=Realism(pit_crew=True))
    pits, film, seen = race.pits, StopRecorder(race), []
    race.cleared[1:] = True
    pits.calls[0] = 2
    pits._take(0, pits.lane.limit_start)
    race.sim.v[0] = pits.lane.speed_limit
    for _ in range(4000):
        if pits.inside[0]:
            pits._move(0)
        race.cleared[0] = not pits.inside[0]
        race.t += race.sim.dt
        pose = np.zeros((3, 7))
        pose[:, 0], pose[:, 1], pose[:, 3] = race.sim.x, race.sim.y, race.sim.heading
        film.after_step(pose)
        seen += [(race.t, crew) for crew in film.now]
        if film.clips:
            break
    return race, film, seen


def test_a_stop_is_kept_from_the_arrival_to_after_the_departure(filmed):
    race, film, _ = filmed
    clip, record = film.clips[0], race.pits.boxes.records[0]
    assert clip.record is record
    assert clip.times[0] == pytest.approx(record.stopped - BEFORE_S, abs=0.1) and clip.times[-1] == pytest.approx(record.released + AFTER_S, abs=0.1)
    assert len(clip.poses) == len(clip.times) == len(clip.crews) == len(clip.compounds)
    standing = [p[0, :2] for t, p in zip(clip.times, clip.poses) if record.stopped + 0.1 < t < record.released - 0.1]
    assert np.ptp(standing, axis=0).max() < 0.05


def test_the_crews_clock_runs_through_the_whole_stop(filmed):
    race, _, seen = filmed
    record = race.pits.boxes.records[0]
    clock = {round(t, 2): crew.t for t, crew in seen if crew.car == 0}
    before = [v for t, v in clock.items() if t < record.stopped - 0.2]
    assert max(before) < 0 and min(before) < -4
    assert np.diff(list(clock.values())).min() >= 0, "time does not run back"
    during = [v for t, v in clock.items() if record.stopped + 0.1 < t < record.released]
    assert min(during) >= 0 and max(during) <= record.work.total + 0.1
    assert max(clock.values()) > record.work.total + 3


def test_nobody_is_at_the_box_without_a_stop():
    race = full_race("Spielberg", 3, 9, seed=3, realism=Realism(pit_crew=True))
    assert crews_at_work(race) == []
    assert crews_at_work(full_race("Spielberg", 3, 9, seed=3, realism=Realism())) == []


def test_the_log_has_a_line_for_every_stop(filmed, tmp_path):
    race, _, _ = filmed
    path = tmp_path / "stops" / "race.csv"
    write_stops(path, race.pits.boxes.records, ["PPO", "SAC", "TQC"])
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    record = race.pits.boxes.records[0]
    assert len(rows) == 1 and rows[0]["driver"] == "PPO"
    assert float(rows[0]["standing_s"]) == pytest.approx(record.stand, abs=0.001)
    assert float(rows[0]["rear_left_tight_s"]) == pytest.approx(record.work.wheels[2].tight, abs=0.001)


def test_the_window_shows_the_crew_and_plays_a_stop_again():
    done = subprocess.run([sys.executable, "-c", WINDOW], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2500:]


WINDOW = """
from f1sim.viewer.race import RaceView, open_window
from f1sim.viewer.grand_prix import RaceSession
app = open_window("test", offscreen=True)
view = RaceView(RaceSession("Spielberg", cars=3, laps=6), "", "")
view.ignore = True
view.input("k")                     # nothing to show yet
assert not view.crews.replaying
race = view.session.race
while race.t < 20:
    view.session.step()
race.pits.calls[0] = 2
for _ in range(6000):
    view.advance(0.05)
    if race.pits._stand[0] > 0.8:
        break
view.follow(0)
view.advance(0.0)
assert 0 in [crew.car for crew in view.crews.shown] and view.cars[0].wheels.isHidden()
team = view.crews._teams[next(crew.box for crew in view.crews.shown if crew.car == 0)]
places = [tuple(round(x, 2) for x in wheel.getPos()) for wheel in team._wheels]
assert len(set(places)) == 8, places
assert view.cars[0].getY() > view.now[0, 2] + 0.04
crew = next(crew for crew in view.crews.shown if crew.car == 0)
lamps = view.crews.lights._lamps
assert view.hud.pit.visible and view.hud.pit.clock.text == f"{race.pits._stand[0]:.1f}"
assert lamps[crew.box, "red"].visible and (crew.box, "green") not in lamps
view.set_view("trackside")
view.advance(0.0)
assert view.shot == view.crews._shot(crew.box), "the camera at the box has it"
view.set_view("chase")
while not view.crews.film.clips:
    view.advance(0.05)
assert not view.cars[0].wheels.isHidden()
live, t = view.now.copy(), race.t
view.input("k")
assert view.crews.replaying
for _ in range(60):
    view.advance(0.1)
assert race.t == t and not view.hud.tower.visible, "the race waits"
assert view.crews.shown and view.hud.pit.visible
view.input("escape")
view.advance(0.0)
assert view.hud.tower.visible and not view.crews.replaying and abs(view.cars[0].getX() - view.now[0, 0]) < 5
teams = [team.root for team in view.crews._teams.values()]
view.change_track("Monza")
assert not view.hud.pit.visible
assert teams and all(root.isEmpty() for root in teams), "no crew stays behind"
"""
