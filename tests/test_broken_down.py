"""A car that breaks down in front of others is passed at once: nobody stops behind it and pushes."""
import numpy as np
import pytest

from f1sim.race.sessions import RealSimulator, field_of, new_entries


@pytest.mark.parametrize("track, place", [("Spielberg", 2700.0), ("Monza", 1900.0)])   # before a bend, and before the slowest corner
def test_the_next_car_goes_by_without_a_stop_or_a_push(track, place):
    """How soon depends on how far behind it was when the other one broke down (Monza: 72 to 222 m with three seeds)."""
    race, control, drivers = RealSimulator(field_of(new_entries(6), 1))._open(track, list(range(6)), 6, 1)
    broken = behind = None
    slowest = np.inf
    while race.t < 260:
        race.step(drivers.act())
        control.update()
        if broken is None:
            order = np.argsort(-race.distance)
            if race.laps_done[order[2]] >= 1 and race.sim.s[order[2]] > place:
                broken, behind, hits, since = order[2], order[3], race.hits.sum(), race.t
                race.damage.stopped[broken] = True
        else:
            slowest = min(slowest, race.sim.v[behind])
            if race.distance[behind] > race.distance[broken] + 5 or race.t > since + 30:
                break
    assert race.distance[behind] > race.distance[broken] + 5 and race.hits.sum() == hits
    assert slowest > 5.0
