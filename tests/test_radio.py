"""What drivers hear: short lines about things that really happen."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.pit_crew import plan_work
from f1sim.race.radio import SHOWN_S
from f1sim.race.realism import Realism
from f1sim.viewer.grand_prix import RaceSession


def listening(distances=(1000.0, 950.0), laps=6):
    race = full_race("Spielberg", len(distances), laps, realism=Realism(radio=True))
    lap = race.sim.tracks[0].length
    for c, d in enumerate(distances):
        race.place(c, lap + d, 0.0, 60.0)
    control = RaceControl(race)
    return race, control, RacingDrivers(race, control)


def later(race, radio, seconds):
    race.t += seconds
    radio.update()


def test_a_car_hears_of_the_one_behind_it_and_the_line_goes_again():
    race, _, drivers = listening()
    race.step(np.zeros((2, 2)))
    drivers.radio.update()
    assert drivers.radio.line(0) == "Car behind within a second" and drivers.radio.line(1) == ""
    later(race, drivers.radio, SHOWN_S + 0.1)
    assert drivers.radio.line(0) == ""


def test_the_call_to_the_box_comes_before_lesser_news_and_is_said_once():
    race, _, drivers = listening()
    race.step(np.zeros((2, 2)))
    race.pits.calls[0] = 2
    for _ in range(40):
        later(race, drivers.radio, 0.5)
    lines = [line.text for line in drivers.radio.said[0]]
    assert lines[0] == "Box this lap for hards" and lines.count(lines[0]) == 1


def test_blue_flags_and_penalties_are_heard():
    race, control, drivers = listening()
    control.blue[1] = True
    control.give(0, "5 s", "track limits, 4 times")
    drivers.radio.update()
    assert drivers.radio.line(1).startswith("Blue flag")
    assert drivers.radio.line(0) == "5 s penalty: track limits, 4 times"


def test_no_line_is_long():
    race, control, drivers = listening()
    race.pits.calls[0] = 3
    drivers.radio.update()
    assert all(len(line.text) < 60 for said in drivers.radio.said for line in said)


def test_the_window_shows_the_lights_and_the_radio():
    session = RaceSession("Spielberg", cars=2, laps=3)
    session.step()
    assert session.message() == "1 OF 5 LIGHTS" and session.radio_line(0) == ""
    while session.race.t < 1.0:
        session.step()
    session.race.pits.calls[0] = 1
    for _ in range(6):  # the pit wall looks four times a second
        session.step()
    assert session.message() == "" and session.radio_line(0) == "Box this lap for mediums"


def test_at_the_box_the_driver_hears_what_is_wrong():
    race = full_race("Spielberg", 2, 6, realism=Realism(radio=True, slow_stops=True, pit_crew=True))
    radio, pits = RacingDrivers(race, RaceControl(race)).radio, race.pits
    work = plan_work(np.random.default_rng(0), 2.3)
    pits.inside[0], pits._served[0] = True, False

    def heard(stand, **changed):
        pits.boxes.work[0], pits._stand[0] = work._replace(**changed), stand
        return list(radio._at_the_box(0).values())

    assert heard(1.0) == [] and heard(2.5) == ["Hold, traffic"]
    assert heard(3.5, total=5.0, fault="stuck nut", corner=2) == ["Stuck nut, rear left"]
    assert heard(3.5, total=5.0, fault="jack slips", corner=-1) == ["Jack slips"]
    assert heard(3.5, total=9.0, nose=True) == ["Wait, new front wing"]
