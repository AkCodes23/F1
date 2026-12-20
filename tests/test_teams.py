"""The eight real teams of the race window, and how the cars of a field are paired."""
import numpy as np
import pytest

from f1sim.race.teams import MOST, team_count, team_mates, team_of
from f1sim.viewer.liveries import LIVERIES, TEAMS, badges, line_up


def test_sixteen_cars_make_eight_teams_and_a_full_grid_eleven():
    assert team_count(16) == 8 and team_count(22) == 11 and team_count(1) == 8
    assert team_of(0, 16) == team_of(8, 16) == 0 and team_of(0, 22) == team_of(11, 22) == 0
    assert MOST == 22


@pytest.mark.parametrize("cars", [1, 8, 9, 16, 17, 22])
def test_mates_know_each_other_and_share_a_team(cars):
    mate = team_mates(cars)
    for c in np.flatnonzero(mate >= 0):
        assert mate[mate[c]] == c != mate[c] and team_of(c, cars) == team_of(mate[c], cars)
    assert (mate >= 0).sum() == 2 * max(cars - team_count(cars), 0)


def test_the_eight_teams_have_the_names_that_were_asked_for():
    names = [t.team for t in TEAMS]
    assert names == ["Red Bull", "Mercedes", "McLaren", "Ferrari", "Audi", "Williams", "Aston Martin", "Alpine"]
    assert len({t.code for t in TEAMS}) == 8 and len({n for t in TEAMS for n in t.numbers}) == 16


def test_a_field_of_up_to_sixteen_wears_the_real_teams_and_a_bigger_one_the_invented():
    assert badges(16) == TEAMS and badges(22) == LIVERIES
    field = line_up(16)
    assert [e["team"] for e in field[:8]] == [e["team"] for e in field[8:]] == [t.team for t in TEAMS]
    assert len({e["name"] for e in field}) == 16 and field[8]["second"] and not field[0]["second"]
