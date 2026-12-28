"""What the panel of a stop says, from the entry of the lane to after its exit, checked against the record of the same stop."""
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.race.full_race import full_race
from f1sim.race.penalties import Penalties
from f1sim.race.pit_crew import WHEELS, Wheel, Work
from f1sim.race.realism import Realism
from f1sim.viewer.pit_clock import (BARE, COMING, GONE, GREEN, HELD, KEPT_S, NEW, OLD, PENALTY, RED, THROUGH, TIGHT, WORKING, PitClock, Stop, box_time,
                                    light, of_record, wheels_of, words)
from f1sim.viewer.timing import PIT, Row, cell

CLEAN = Work(0.3, (Wheel(0.45, 0.8, 1.2, 1.65),) * 4, 1.8, 2.0, 2.2)


def stop(t, work=CLEAN, phase=WORKING, **more):
    return Stop(0, 5, phase, 10.0, t, t, work=work, **more)


def through_the_lane(penalty=0.0, only_through=False):
    """One car alone, at every step: (time, what the clock says, what the tower says)."""
    race = full_race("Spielberg", 3, 9, seed=3, realism=Realism(pit_crew=True))
    pits, book = race.pits, Penalties(race)
    clock, seen = PitClock(race, book), []
    race.cleared[1:] = True
    pits.calls[0] = 2
    pits._take(0, pits.lane.limit_start - 5)
    race.sim.v[0] = pits.lane.speed_limit
    book._due[0], book.seconds[0], pits._served[0] = penalty, penalty, only_through
    for _ in range(4000):
        if pits.inside[0]:
            pits._move(0)
            book._hold(pits)
        race.t += race.sim.dt
        clock.after_step()
        seen.append((race.t, clock.of(0), box_time(race, 0)))
        if clock.of(0) is None:
            break
    return race, seen


@pytest.fixture(scope="module")
def stopped():
    return through_the_lane()


def test_a_stop_goes_through_its_parts_in_order_and_then_disappears(stopped):
    _, seen = stopped
    phases = [now.phase for _, now, _ in seen if now]
    assert list(dict.fromkeys(phases)) in ([COMING, WORKING, GONE], [COMING, WORKING, HELD, GONE])
    assert seen[-1][1] is None and len(seen) < 4000


def test_both_clocks_end_at_what_the_record_says(stopped):
    race, seen = stopped
    record, last = race.pits.boxes.records[0], [now for _, now, _ in seen if now][-1]
    assert last.stand == pytest.approx(record.stand) and last.lane == pytest.approx(record.lane)
    assert (last.old, last.new, last.age) == (record.old, record.new, record.age)
    for name in ("stand", "lane"):
        assert np.diff([getattr(now, name) for _, now, _ in seen if now]).min() >= -1e-9, name


def test_the_result_stays_for_a_while_after_the_lane(stopped):
    race, seen = stopped
    left = race.pits.boxes.records[0].left
    assert [t for t, now, _ in seen if now][-1] > left + KEPT_S - 0.1


def test_the_tower_shows_the_same_time(stopped):
    _, seen = stopped
    assert all(tower == pytest.approx(now.stand, abs=0.051) for _, now, tower in seen if now and tower is not None)
    assert seen[0][2] is None
    row = Row(0, 1, 1, "PPO", "pit", status=PIT)
    assert cell(row._replace(box="2.3"), "interval") == "BOX 2.3" and cell(row, "interval") == "IN PIT"


def test_a_replay_says_what_was_said_live(stopped):
    race, seen = stopped
    record = race.pits.boxes.records[0]
    for t, live, _ in seen:
        if live and record.stopped + 0.1 < t < record.released - 0.1:
            again = of_record(record, t)
            assert (again.phase, again.new) == (live.phase, live.new) and again.stand == pytest.approx(live.stand, abs=0.11)


def test_a_penalty_is_served_before_the_clock_of_the_stop_starts():
    race, seen = through_the_lane(penalty=5.0)
    waits = [now for _, now, _ in seen if now and now.phase == PENALTY]
    assert max(now.penalty for now in waits) > 4.8 and np.diff([now.penalty for now in waits]).max() <= 0
    assert max(now.stand for now in waits) < 0.1 and all(light(now) == RED and words(now)[0] == "amber" for now in waits)
    last = [now for _, now, _ in seen if now][-1]
    assert last.stand == pytest.approx(race.pits.boxes.records[0].stand) and last.stand < 6


def test_a_drive_through_has_no_stop():
    _, seen = through_the_lane(only_through=True)
    shown = [now for _, now, _ in seen if now]
    assert {now.phase for now in shown} == {THROUGH} and all(tower is None for _, _, tower in seen)
    assert shown[-1].lane == shown[-20].lane > 5


def test_every_wheel_goes_from_the_old_tyre_to_a_tight_new_one():
    assert [wheels_of(stop(t))[0][0] for t in (0.1, 1.0, 1.3, 1.7)] == [OLD, BARE, NEW, TIGHT]
    assert wheels_of(stop(1.7))[2] == (TIGHT, 1.65)


def test_the_lamp_is_green_only_when_the_car_may_go():
    assert [light(stop(t)) for t in (0.0, 1.9, 2.0)] == [RED, RED, GREEN]
    assert light(stop(2.2, phase=HELD)) == RED and light(stop(2.2, phase=GONE)) == GREEN and light(stop(0, phase=COMING)) == RED


@pytest.mark.parametrize("fault, corner", [("stuck nut", 2), ("nut does not tighten", 1), ("jack slips", -1), ("slow getaway", -1)])
def test_a_fault_is_named_when_it_can_be_seen_and_not_before(fault, corner):
    slow = [Wheel(2.4, 2.8, 3.2, 3.6) if k == corner else CLEAN.wheels[0] for k in range(4)]
    work = {"jack slips": Work(2.3, (Wheel(2.45, 2.8, 3.2, 3.65),) * 4, 3.8, 4.0, 4.2, fault),
            "slow getaway": CLEAN._replace(total=4.2, fault=fault)}.get(fault, Work(0.3, tuple(slow), 3.8, 4.0, 4.2, fault, corner))
    name = fault.capitalize() + (f", {WHEELS[corner]}" if corner >= 0 else "")
    said = [words(stop(t, work)) for t in np.arange(0.0, 4.2, 0.05)]
    assert ("amber", name) in said and said[0] != ("amber", name)
    assert words(stop(4.2, work, GONE)) == ("amber", name)


def test_a_car_held_for_traffic_reads_how_long():
    assert words(stop(2.2, phase=GONE)) == (GREEN, "Good stop")
    assert words(stop(2.2, phase=GONE)._replace(stand=3.5)) == ("amber", "Held 1.3 s for traffic")


def test_a_race_without_pits_has_nothing_to_say():
    race = SimpleNamespace(pits=None, t=0.0, sim=SimpleNamespace(n_cars=2))
    clock = PitClock(race)
    clock.after_step()
    assert clock.of(0) is None and box_time(race, 0) is None
