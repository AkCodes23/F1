"""Out of the pit lane onto the road (race/pit_exit.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race

ROAD_MPS = 55.0


def leave(track, meets_at=None, seconds=14.0):
    """Cars 1 and 2, 20 m apart, leave the lane; car 0 passes the end of it at `meets_at` s, steadily and on that side of the road.
    Returns the time at which car 1 is out, the hardest braking of a car in the lane, the lowest speed, and the race."""
    race = Race(track, cars=3, laps=3, wearing=True, pits=True, fuel=20)
    pits, sim, lane = race.pits, race.sim, race.pits.lane
    road, lap = sim.tracks[0], sim.tracks[0].length
    x, y, _ = lane.pose_at(lane.length)
    side = road.project(float(x), float(y), hint_s=lane.exit_s).lateral
    for c in (1, 2):
        d = lane.limit_end - 20.0 * c
        race.place(c, lap + float(lane.track_s_at(d)), 0.0, lane.speed_limit)
        pits._take(c, d)
        pits._served[c] = True
    race.place(0, lap + 0.5 * lap, 0.0, 0.0)
    sim.held[0] = True
    drivers, out_at, hardest, lowest = RaceDrivers(race), None, 0.0, np.inf
    while race.t < seconds:
        if meets_at is not None and race.t < meets_at + 0.4:   # then its driver takes over
            race.place(0, lap + lane.exit_s + ROAD_MPS * (race.t - meets_at), side, ROAD_MPS)
            sim.held[0] = False
        before, inside = sim.v.copy(), pits.inside.copy()
        race.step(drivers.act())
        hardest = max(hardest, float((before - sim.v)[1:][inside[1:]].max(initial=0.0)) / sim.dt)
        lowest = min(lowest, float(sim.v[1:].min()))
        if out_at is None and not pits.inside[1]:
            out_at = race.t
    return out_at, hardest, lowest, race


@pytest.mark.parametrize("track", ["Monza", "Spielberg"])
def test_a_car_joins_behind_the_one_it_would_meet_and_never_stops_dead(track):
    free, _, _, _ = leave(track)
    for late in (-0.1, 0.0, 0.1):
        out_at, hardest, lowest, race = leave(track, free + late)
        assert hardest < 36, "a car in the lane loses speed as with brakes, not at once"
        assert lowest > 12 and race.hits.sum() == 0 and not race.out[1:].any() and not race.pits.inside.any()
        assert out_at < free + 2.0
