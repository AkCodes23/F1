"""Pit stops that vary as real ones do."""
import numpy as np

from f1sim.race.full_race import full_race
from f1sim.race.pitstops import STAND_S
from f1sim.race.realism import NOTHING, Realism
from f1sim.race.slow_stops import STUCK_S, standing_time


def test_the_spread_is_that_of_real_stops():
    times = standing_time(np.random.default_rng(0).random(20000))
    assert abs(np.median(times) - 2.6) < 0.05 and abs(times.mean() - 2.83) < 0.08
    assert 0.05 < (times > STUCK_S).mean() < 0.09 and times.min() >= 1.8 and times.max() < 7


def test_a_stop_stands_as_long_as_drawn_and_the_same_race_repeats_it():
    def stands(realism, seed):
        race = full_race("Spielberg", 1, 9, seed=seed, realism=realism)
        pits = race.pits
        pits.calls[0] = 2
        pits._take(0, float(pits.lane.box_d[0]) - 1.0)
        while not pits._served[0]:
            pits._move(0)
        return pits._stand[0], pits.stand(0) if realism is NOTHING else pits.stand.last[0]

    drawn = [stands(Realism(slow_stops=True), seed) for seed in (1, 1, 2)]
    assert all(abs(stood - wanted) <= 0.051 for stood, wanted in drawn)
    assert drawn[0] == drawn[1] != drawn[2]
    assert abs(stands(NOTHING, 1)[0] - STAND_S) <= 0.051
