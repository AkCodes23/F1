"""Cars of one team: no fights, and the slower one lets the faster one by when asked."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import ControlParams, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.realism import RACE_DAY, SEASON, Realism
from f1sim.race.teams import SMALL as TEAMS


def two_of_a_team(seconds, pace, gap=25.0, team_orders=True):
    """Car TEAMS is just behind car 0, its team mate; the other cars are out."""
    race = full_race("Spielberg", TEAMS + 1, 12, realism=Realism(team_orders=team_orders))
    race.pits._asked[:] = True
    race.out[1:TEAMS] = race.cleared[1:TEAMS] = True
    lap = race.sim.tracks[0].length
    race.place(0, lap + 700.0, 0.0, 60.0)
    race.place(TEAMS, lap + 700.0 - gap, 0.0, 60.0)
    control = RaceControl(race, ControlParams(neutralise=False))  # no safety car for the nine that are out
    paces = np.full(TEAMS + 1, 0.95)
    paces[[0, TEAMS]] = pace
    drivers = RacingDrivers(race, control, pace=paces, fast=True)
    attacked = asked = False
    while race.t < seconds:
        race.pits._asked[:] = True
        race.step(drivers.act())
        control.update()
        attacked |= bool(drivers._attacks[TEAMS]) and not asked
        asked |= bool(drivers.orders and drivers.orders.asked[0])
    return race, drivers, asked, attacked


def test_team_mates_are_found_as_the_liveries_pair_them():
    race = full_race("Spielberg", 16, 3, realism=SEASON)
    drivers = RacingDrivers(race, RaceControl(race))
    assert drivers.orders.mate[0] == TEAMS and drivers.orders.mate[TEAMS] == 0
    assert SEASON.team_orders and not RACE_DAY.team_orders


def test_the_slower_one_is_asked_and_lets_the_faster_one_by():
    race, drivers, asked, attacked = two_of_a_team(90.0, (0.93, 0.98))
    assert asked and not attacked and race.distance[TEAMS] > race.distance[0]
    assert race.hits.sum() == 0 and drivers.orders.given == 1


def test_equally_fast_ones_stay_as_they_are():
    race, drivers, asked, attacked = two_of_a_team(60.0, (0.96, 0.96))
    assert not asked and not attacked and race.distance[TEAMS] < race.distance[0] and race.hits.sum() == 0
