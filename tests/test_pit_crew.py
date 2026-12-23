"""The work at the box: jacks and wheels, crews that differ, the release, two cars of a team, tyre sets and the log."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.condition_params import HARD, MEDIUM, SOFT
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.pit_box import CROWD_S
from f1sim.race.pit_crew import CREWS, FAULTS, WHEELS, crew_luck, plan_work
from f1sim.race.realism import NOTHING, Realism
from f1sim.race.slow_stops import standing_time
from f1sim.race.strategy import Situation, StintModel, decide

CREW = Realism(slow_stops=True, pit_crew=True)


def stop(race, *cars, gap_m=40.0, seconds=60.0):
    """Cars come down the lane one behind the other, until all have left it."""
    pits = race.pits
    race.cleared[[c for c in range(race.sim.n_cars) if c not in cars]] = True   # nobody stands at the exit
    for k, c in enumerate(cars):
        pits.calls[c] = HARD
        pits._take(c, min(pits.lane.limit_start + 150.0, pits.lane.box_d.min() - 60.0) - k * gap_m)   # a lane from a map has early boxes
        race.sim.v[c] = pits.lane.speed_limit
    for _ in range(int(seconds / race.sim.dt)):
        for c in sorted(np.flatnonzero(pits.inside), key=lambda c: -pits._d[c]):
            pits._move(c)
        race.t += race.sim.dt
        race.cleared[list(cars)] = ~pits.inside[list(cars)]   # nobody drives them on from the exit
        if not pits.inside.any():
            return pits.boxes.records if pits.boxes else []
    raise AssertionError("still in the lane")


def test_the_slowest_wheel_and_the_drop_end_at_the_time_of_the_whole_stop():
    rng = np.random.default_rng(0)
    for total in (1.8, 2.2, 2.6, 3.5, 6.0):
        for _ in range(50):
            work = plan_work(rng, total)
            assert len(work.wheels) == 4 and work.fault in FAULTS
            for wheel in work.wheels:
                assert 0 < wheel.nut_off < wheel.old_off < wheel.new_on < wheel.tight < work.drop
            assert 0 < work.jacks_up < work.drop < work.green <= work.total == pytest.approx(total)
            assert max(w.tight for w in work.wheels) == pytest.approx(work.drop, abs=0.2)


def test_normal_stops_have_no_fault_and_long_ones_name_the_cause():
    rng = np.random.default_rng(1)
    assert all(plan_work(rng, 2.5).fault == "" for _ in range(50))
    slow = [plan_work(rng, 5.0) for _ in range(300)]
    assert all(work.fault for work in slow) and len({work.fault for work in slow}) >= 4
    stuck = next(work for work in slow if work.fault == "stuck nut")
    times = sorted(w.tight for w in stuck.wheels)
    assert times[3] - times[2] > 1.5 and stuck.wheels[stuck.corner].tight == times[3]


def test_crews_differ_as_much_as_real_ones_and_the_field_as_a_whole_stays_the_same():
    rng = np.random.default_rng(2)
    times = np.array([standing_time([crew_luck(team, u) for u in rng.random(4000)]) for team in range(CREWS)])
    middles = np.median(times, axis=1)
    assert 0.5 < np.ptp(middles) < 0.9                       # 2.3 to 3.0 s in 2025
    assert np.median(times) == pytest.approx(2.6, abs=0.05) and 0.05 < (times > 4).mean() < 0.09
    assert middles[0] == pytest.approx(np.median(standing_time([crew_luck(0, u) for u in rng.random(4000)])), abs=0.05)


def test_every_stop_is_written_down():
    race = full_race("Spielberg", 1, 9, seed=3, realism=CREW)
    (record,) = stop(race, 0)
    assert record.car == 0 and record.new == HARD and record.old != HARD
    assert record.stand == pytest.approx(record.work.total, abs=0.06) and record.held == 0
    assert record.lane > record.stand + 10 and record.entered < record.stopped < record.released < record.left
    assert record.stopped + record.stand == pytest.approx(record.released, abs=0.06)
    race = full_race("Spielberg", 1, 9, seed=3, realism=NOTHING)
    assert stop(race, 0) == []


def test_a_car_is_held_while_another_one_passes_its_box():
    race = full_race("Spielberg", 3, 9, seed=3, realism=CREW)
    pits = race.pits
    pits.boxes.error = 0.0
    pits.calls[:2] = HARD
    pits._take(0, float(pits.lane.box_d[0]) - 0.04)
    race.sim.v[1] = 0
    while pits.boxes.work[0] is None or pits._stand[0] < pits.boxes.work[0].total - 0.3:
        pits._move(0)
    pits._take(1, float(pits.lane.box_d[0]) - 12.0)   # its own box is further on
    pits._box = lambda c: 5 * c
    race.sim.v[1] = pits.lane.speed_limit
    for _ in range(400):
        pits._move(1)
        if pits.inside[0]:
            pits._move(0)
            if not pits._served[0] and pits._stand[0] > pits.boxes.work[0].total:
                assert pits._d[1] < pits.lane.box_d[0] + 25
    record = next(r for r in pits.boxes.records if r.car == 0)
    assert 0.1 < record.held < 3 and not record.unsafe


def test_a_wrong_wave_is_an_unsafe_release_and_costs_a_penalty():
    race = full_race("Spielberg", 2, 9, seed=3, realism=CREW)
    control = RaceControl(race)
    race.pits.boxes.error = 1.0
    race.pits._box = lambda c: 5 * c
    pits = race.pits
    pits.calls[:] = HARD
    pits._take(0, float(pits.lane.box_d[0]) - 0.04)
    while pits.boxes.work[0] is None or pits._stand[0] < pits.boxes.work[0].total - 0.2:
        pits._move(0)
    pits._take(1, float(pits.lane.box_d[0]) - 12.0)
    race.sim.v[1] = pits.lane.speed_limit
    while not pits._served[0]:
        pits._move(1), pits._move(0)
    control.update()
    assert [e.reason for e in control.log if e.penalty] == ["unsafe release"]


def test_the_second_car_of_a_team_waits_and_the_pit_wall_knows_it_before():
    race = full_race("Spielberg", 9, 9, seed=3, realism=CREW)   # cars 0 and 8 share a box
    pits = race.pits
    alone = pits.situation(8).pit_loss
    pits.calls[0] = HARD
    assert pits.situation(8).pit_loss - alone > 1.5
    race = full_race("Spielberg", 9, 9, seed=3, realism=CREW)
    records = stop(race, 0, 8, gap_m=12.0)
    assert records[1].queued > 1.0 and records[0].queued < 0.5


def test_a_stop_is_cheaper_behind_the_safety_car():
    race = full_race("Spielberg", 1, 9, realism=CREW)
    green = race.pits.situation(0).pit_loss
    race.pits.neutral_share[:] = 0.62
    assert 5 < green - race.pits.situation(0).pit_loss < 14


def test_the_pit_wall_expects_the_standing_time_of_its_own_crew():
    race = full_race("Spielberg", 8, 9, realism=CREW)
    losses = np.array([race.pits.situation(c).pit_loss for c in range(8)])
    expected = [standing_time([crew_luck(c, u) for u in (np.arange(400) + 0.5) / 400]).mean() for c in range(8)]
    assert losses - losses[0] == pytest.approx(np.array(expected) - expected[0], abs=0.02)


def test_no_tyre_is_fitted_that_the_team_has_no_set_of_any_more():
    race = full_race("Spielberg", 1, 40, realism=CREW)
    pits = race.pits
    now = Situation(MEDIUM, 25, 20, 20.0, used=(HARD,))
    wanted = decide(now, pits.model).compound
    assert wanted is not None
    other = decide(replace(now, can_fit=tuple(k for k in (SOFT, MEDIUM, HARD) if k != wanted)), pits.model).compound
    assert other != wanted
    before = pits.boxes.sets[0].copy()
    stop(race, 0)
    assert before[HARD] - pits.boxes.sets[0][HARD] == 1
    pits.boxes.sets[0][:3] = 0
    assert pits.situation(0).can_fit == (3, 4)


def test_the_cost_of_a_full_lane_counts_for_a_stop_now_and_not_for_a_later_one():
    race = full_race("Spielberg", 8, 9, seed=3, realism=CREW)
    pits, alone = race.pits, race.pits.situation(7)
    assert alone.pit_loss == pytest.approx(alone.pit_loss_later[0])
    pits.calls[:3] = HARD
    full = pits.situation(7)
    assert full.pit_loss == pytest.approx(alone.pit_loss + 3 * CROWD_S) and full.pit_loss_later[0] == pytest.approx(alone.pit_loss_later[0])


def test_a_stop_costs_more_while_the_lane_is_full():
    """Or else all cars on the same tyres would stop in the same lap."""
    race = full_race("Spielberg", 8, 9, seed=3, realism=CREW)
    pits, alone = race.pits, race.pits.boxes.extra_loss(7)
    for k in range(3):
        pits.calls[k] = HARD
        pits._take(k, 100.0 + 30 * k)
    assert pits.boxes.extra_loss(7) == pytest.approx(alone + 3 * CROWD_S)
    for k in range(3):
        pits._served[k] = True     # on their way out
    assert pits.boxes.extra_loss(7) == pytest.approx(alone)
