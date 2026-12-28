"""A car that lets another by slows down a little for it. It never stops on the road."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import GREEN, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.paths import LINE
from f1sim.race.realism import Realism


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
