"""Moments in which a race driver had no good answer (race/drivers.py, race/pit_exit.py, sim/hands.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import DRIFTS_M, STRAIGHT_BEND, TURNS_MOST, RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.race.paths import LINE
from f1sim.race.race import Race

CAR = "f1-2025-calibrated"


def test_the_bend_of_a_line_that_begins_just_before_the_finish_line_is_found():
    """np.interp wants rising places: at Yas Marina it gave one value for the whole lap, and the rule for cars washed wide never acted."""
    drivers = RaceDrivers(full_race("YasMarina", 2, 2, CAR, seed=1))
    line = drivers.expert.plans[LINE].line
    assert line.station_s[0] > line.station_s[1]
    bends = drivers._bend_at(LINE, line.station_s[1:])
    assert np.allclose(bends, line.curvature[1:], atol=1e-9)
    assert (np.abs(bends) > STRAIGHT_BEND).mean() > 0.2


def test_the_wheel_is_held_short_of_the_limit_while_the_brakes_need_the_front_tyres():
    """Suzuka, 130R: a wheel turned as far as the tyres go under braking threw the car wide when the brakes let go."""
    race = full_race("Suzuka", 2, 2, CAR, seed=1)
    drivers = RaceDrivers(race)
    race.sim.last_pedal[:] = -1.0, 0.5
    drivers.act()
    assert drivers.expert.hands.front_most.tolist() == [TURNS_MOST, 1.0]


def into_the_hairpin(flat):
    """Car 0 arrives much too fast behind car 1, which is on the apex of the hairpin at Yas Marina."""
    race = full_race("YasMarina", 2, 2, CAR, seed=1)
    drivers, sim = RaceDrivers(race), race.sim
    lap = drivers.paths.length
    for c, s, v in ((0, 2617.0, 44.0), (1, 2639.0, 25.0)):
        race.place(c, lap + s, float(drivers.paths.lateral(LINE, s)), v)
        drivers.expert.path[c] = LINE
    if flat:
        race.trouble._pressures.puncture(0, 0, 3.0)
    race.step(drivers.act())
    return drivers.act()


def test_a_driver_who_lost_a_tyre_goes_straight_on_when_he_would_hit_the_car_on_the_apex():
    assert into_the_hairpin(flat=True)[0].tolist() == [0.0, -1.0]
    assert into_the_hairpin(flat=False)[0, 0] != 0.0


@pytest.mark.parametrize("first, apart", [(110.0, 20.0), (110.0, 45.0), (200.0, 45.0)])
def test_a_car_that_leaves_the_pits_finds_a_gap_in_a_queue(first, apart):
    """São Paulo: it made room for one car of a queue after the other, met the next and stood still from 45 m/s within a step."""
    race = Race("SaoPaulo", car=CAR, cars=8, laps=3, wearing=True, pits=True, fuel=20)
    pits, sim, lane = race.pits, race.sim, race.pits.lane
    lap, d = sim.tracks[0].length, lane.length - 150.0
    race.place(0, lap + float(lane.track_s_at(d)), 0.0, 60.0)
    pits._take(0, d)
    pits._served[0] = True
    for c in range(1, 8):
        race.place(c, lap + lane.exit_s - first - apart * (c - 1), pits.exit._side, 75.0)
    drivers, v, hardest = RaceDrivers(race), 60.0, 0.0
    sim.v[0] = v
    while pits.inside[0] and race.t < 15:
        race.step(drivers.act())
        hardest, v = max(hardest, (v - sim.v[0]) / sim.dt), sim.v[0]
    assert not pits.inside[0] and hardest < 36 and race.hits.sum() == 0


def test_a_driver_who_brakes_beside_a_soft_verge_aims_inside_the_edge():
    """Melbourne, s 1040: the line runs along the edge there, a car comes to lie 0.35 m outside it under braking, and a wheel on grass spun it."""
    race = full_race("Melbourne", 2, 2, CAR, seed=1)
    drivers, sim = RaceDrivers(race), race.sim
    lap = drivers.paths.length
    def aims(pedal):
        for c in (0, 1):
            race.place(c, lap + 1020.0 - 400.0 * c, float(drivers.paths.lateral(LINE, 1020.0)), 55.0)
            drivers.expert.path[c] = LINE
        for _ in range(40):
            drivers.expert.aside = np.zeros((3, 2))
            sim.last_pedal[:] = pedal
            drivers._keep_on_road(sim.v)
        return float(drivers.expert.aside[0, 0])
    assert abs(aims(0.0)) < 0.1
    assert -DRIFTS_M - 0.05 < aims(-0.8) < -0.2
