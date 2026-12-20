"""A lapped car lets the faster one by: on a straight, off the racing line, without getting in its way."""
import numpy as np

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.giving_way import POSTS
from f1sim.race.paths import LINE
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
        assert drivers.way.took and max(drivers.way.took) <= POSTS, (track, drivers.way.took)
        assert race.hits.sum() == 0 and not race.out.any() and not control.time_penalty.any()


def test_it_leaves_the_racing_line_for_that():
    *_, seen = lapping("Monza", Realism(blue_flags=True))
    assert any(blue and path != LINE and gap < 0 for blue, gap, path, *_ in seen)


def test_the_car_behind_is_by_sooner_than_without():
    def passed_after(realism):
        race, _, _, seen = lapping("Spielberg", realism, seconds=100.0)
        return next((k for k, (_, gap, *_) in enumerate(seen) if gap > 5), len(seen))

    assert passed_after(Realism(blue_flags=True)) < passed_after(NOTHING)
