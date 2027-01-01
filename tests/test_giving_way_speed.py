"""A car that lets another by slows down a little for it. It never stops on the road."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import GREEN, RaceControl
from f1sim.race.drivers import IN_WAY_M, JOIN_S
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE
from f1sim.race.realism import Realism
from f1sim.race.saving import Saving


def followed(track="Spielberg", at=1500.0, seconds=25.0):
    """Car 0 laps car 1, and takes the side to which that one moves.
    Returns the speeds of car 1 while it makes way, and the race control."""
    race = full_race(track, 2, 12, realism=Realism(blue_flags=True))
    race.pits.own_call[:] = True
    lap = race.sim.tracks[0].length
    race.place(0, 3 * lap + at, 0.0, 60.0)
    race.place(1, 2 * lap + at + 30.0, 0.0, 60.0)
    control = RaceControl(race)
    drivers = RacingDrivers(race, control, pace=np.array([0.98, 0.97]), fast=True)
    drivers.rules[:] = True
    usual = drivers._wanted
    drivers._wanted = lambda c, others, ahead: int(drivers.expert.path[1]) if c == 0 else usual(c, others, ahead)
    speeds = []
    while race.t < seconds:
        race.pits.own_call[:] = False
        race.pits._asked[:] = True
        race.step(drivers.act())
        control.update()
        if drivers.way.side[1] != LINE:
            speeds.append(float(race.sim.v[1]))
    return np.array(speeds), control


def test_nobody_stops_on_the_road_because_the_faster_car_stays_behind():
    for track, at in (("Spielberg", 1500.0), ("Catalunya", 1300.0)):   # before: 0 m/s and a safety car on both [M]
        speeds, control = followed(track, at)
        assert len(speeds), track
        assert speeds.min() > 12.0, (track, speeds.min())
        assert control.state == GREEN, track


def test_a_car_that_was_held_up_before_a_corner_does_not_coast_to_a_stop():
    race = full_race("Spielberg", 2, 12)
    drivers = RacingDrivers(race, RaceControl(race), fast=True, saving=Saving(race))
    drivers.saving.fuel[:] = 1.0
    line = drivers.expert.plans[LINE]
    place = int(np.flatnonzero(drivers._to_braking[LINE] > 0)[drivers._to_braking[LINE][drivers._to_braking[LINE] > 0].argmin()])
    lifts = {}
    for speed in (line.speed[place], 2.0):
        race.place(0, float(line.line.station_s[place]), 0.0, float(speed))
        lifts[speed] = drivers._lift(0)
    assert lifts[line.speed[place]] < 0 and lifts[2.0] == np.inf


def test_the_faster_car_does_not_wait_behind_one_that_has_moved_over():
    """Their ways meet again further on. A car that defends comes back there, one that lets him by does not: both went on at 70% of the
    usual speed for a kilometre and a half (Melbourne)."""
    race = full_race("Melbourne", 2, 12, "f1-2025-calibrated", realism=Realism(blue_flags=True))
    lap, drivers = race.sim.tracks[0].length, RacingDrivers(race, RaceControl(race), fast=True)
    for c, path, s in ((0, LINE, 2385.0), (1, LEFT, 2400.0)):
        race.place(c, (5 - c) * lap + s, float(drivers.paths.lateral(path, s)), 55.0)
    drivers.act()
    drivers.expert.path[:] = LINE, LEFT
    ahead = np.array([0.0, 15.0])
    assert drivers._joins(0, 1, JOIN_S) and abs(race.sim.lateral[0] - race.sim.lateral[1]) > IN_WAY_M
    drivers.way.wanted[1], most = True, {}
    for side in (LINE, LEFT):
        drivers.way.side[1] = side
        most[side] = drivers._follow(0, np.array([1]), ahead)
    assert most[LINE] < 20.0 and most[LEFT] == np.inf
