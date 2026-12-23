"""A lapped car lets the faster one by: on a straight, off the racing line, without getting in its way."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.giving_way import IN_WAY_M, POSTS
from f1sim.race.paths import LEFT, LINE, RIGHT
from f1sim.race.realism import NOTHING, Realism


def lapping(track, realism, at=500.0, behind=90.0, seconds=60.0):
    """Car 0 is a lap ahead and catches car 1. Returns the race, the drivers and what happened in every step."""
    race = full_race(track, 2, 12, realism=realism)
    race.pits.own_call[:] = True
    lap = race.sim.tracks[0].length
    race.place(0, 3 * lap + at, 0.0, 60.0)
    race.place(1, 2 * lap + at + behind, 0.0, 60.0)
    control = RaceControl(race)
    drivers = RacingDrivers(race, control, pace=np.array([0.98, 0.94]), fast=True)
    drivers.rules[:] = True
    seen = []
    while race.t < seconds:
        race.pits.own_call[:] = False
        race.pits._asked[:] = True
        race.step(drivers.act())
        control.update()
        seen.append((control.blue[1], race.distance[0] - race.distance[1] - lap, drivers.expert.path[1],
                     race.sim.force[1, 0], race.sim.v[0]))
    return race, control, drivers, seen


def test_the_lapped_car_makes_way_within_the_posts_allowed_and_nobody_touches():
    for track in ("Monza", "Sakhir", "Spielberg"):
        race, control, drivers, seen = lapping(track, Realism(blue_flags=True))
        assert any(blue for blue, *_ in seen) and seen[-1][1] > 0, track
        # At Spielberg the two meet before turn 3 and are nose to tail through it, where nobody can go by: one post more [M].
        most = POSTS + (track == "Spielberg")
        assert drivers.way.took and max(drivers.way.took) <= most, (track, drivers.way.took)
        assert race.hits.sum() == 0 and not race.out.any() and not control.time_penalty.any()


def test_it_leaves_the_racing_line_for_that():
    *_, seen = lapping("Monza", Realism(blue_flags=True))
    assert any(blue and path != LINE and gap < 0 for blue, gap, path, *_ in seen)


def test_the_car_behind_is_by_sooner_than_without():
    def passed_after(realism):
        race, _, _, seen = lapping("Spielberg", realism, seconds=100.0)
        return next((k for k, (_, gap, *_) in enumerate(seen) if gap > 5), len(seen))

    assert passed_after(Realism(blue_flags=True)) < passed_after(NOTHING)


def test_uncalm_rule_driver_keeps_usual_line_and_is_not_marked_could():
    race = full_race("Monza", 2, 12, realism=Realism(blue_flags=True))
    race.pits.own_call[:] = True
    lap = race.sim.tracks[0].length
    race.place(0, 3 * lap + 200.0, 0.0, 60.0)
    race.place(1, 2 * lap + 260.0, 0.0, 60.0)
    control = RaceControl(race)
    drivers = RacingDrivers(race, control, pace=np.array([0.98, 0.94]), fast=True)
    race.sim.lateral[0] = float(drivers.paths.lateral(LINE, race.sim.s[0]))
    drivers.rules[:] = True
    drivers._calm = np.ones(2, dtype=bool)
    drivers._straight = lambda c, seconds: True
    control.update()
    drivers.way.update(np.zeros(2, dtype=bool), np.full(2, -1))
    assert drivers.way.wanted[1]
    assert drivers.way._clear_side(1, 60.0, 400.0) != LINE

    drivers._calm[1] = False
    drivers.rules[1] = True
    chosen = drivers.way.path(1, np.array([0]), control.ahead[1], LINE)
    assert chosen == LINE
    assert not drivers.way._could[1]
    assert drivers.way.side[1] == LINE

    drivers._calm[1] = True
    chosen_calm = drivers.way.path(1, np.array([0]), control.ahead[1], LINE)
    assert chosen_calm != LINE
    assert drivers.way._could[1]
    assert drivers.way.side[1] == chosen_calm

    drivers.way._could[1] = False
    drivers.way.side[1] = LINE
    drivers._calm[1] = False
    drivers.rules[1] = False
    chosen_human = drivers.way.path(1, np.array([0]), control.ahead[1], LINE)
    assert chosen_human != LINE
    assert drivers.way._could[1]
    assert drivers.way.side[1] == LINE


def test_clear_side_excludes_lapping_cars_physical_lateral_side():
    race = full_race("Silverstone", 2, 12, realism=Realism(blue_flags=True))
    race.pits.own_call[:] = True
    lap = race.sim.tracks[0].length
    race.place(0, 3 * lap, 0.0, 40.0)
    drivers = RacingDrivers(race, RaceControl(race), pace=np.array([0.98, 0.94]), fast=True)

    def room(at):
        """m between the racing line and each half of the road where the car would make way."""
        places = at + np.linspace(0.7 * 40.0, 3.0 * 40.0, 6)
        line = drivers.paths.lateral(LINE, places)
        return [np.abs(drivers.paths.lateral(side, places) - line).min() for side in (LEFT, RIGHT)]

    # Where both halves are clear of the line depends on the track data: it was at 4300 m once, and is not any more
    at = next(at for at in np.arange(100.0, lap, 25.0) if min(room(at)) > IN_WAY_M + 0.1)
    race.place(0, 3 * lap + at - 40.0, 0.0, 40.0)
    race.place(1, 2 * lap + at, 0.0, 40.0)
    control = drivers.control
    control.update()
    drivers.way.update(np.zeros(2, dtype=bool), np.full(2, -1))
    assert drivers.way.wanted[1]
    drivers.expert.path[0] = LINE

    line_at_0 = float(drivers.paths.lateral(LINE, race.sim.s[0]))
    race.sim.lateral[0] = line_at_0 + 1.0
    assert drivers.way._clear_side(1, 40.0, 400.0) == RIGHT

    race.sim.lateral[0] = line_at_0 - 1.0
    assert drivers.way._clear_side(1, 40.0, 400.0) == LEFT

    drivers.expert.path[0] = LEFT
    race.sim.lateral[0] = line_at_0 - 1.0
    assert drivers.way._clear_side(1, 40.0, 400.0) == LINE
