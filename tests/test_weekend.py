"""Qualifying, grid, parc ferme and the weekend that joins them.

Times of Melbourne 2025 from the Wikipedia page of the race, read on 2026-12-19.
"""
import pytest

from f1sim.race.points import season_rules
from f1sim.race.weekend import Classification, ParcFermeBreach, Qualifying, Weekend, form_grid

# Car number: seconds past 1:15 in Q1, Q2, Q3, in the published order. Bearman (87) set no time
MELBOURNE = {
    4: (0.912, 0.415, 0.096), 81: (1.062, 0.468, 0.180), 1: (1.018, 0.565, 0.481), 63: (0.971, 0.789, 0.546),
    22: (1.225, 1.009, 0.670), 23: (1.245, 1.017, 0.737), 16: (1.029, 0.827, 0.755), 44: (1.213, 0.919, 0.973),
    10: (1.328, 1.112, 0.980), 55: (1.360, 0.931, 1.062), 6: (1.354, 1.175), 14: (1.288, 1.453), 18: (1.369, 1.483),
    7: (1.315, 1.863), 5: (1.516, 2.520), 12: (1.525,), 27: (1.579,), 30: (2.094,), 31: (2.174,), 87: (),
}
Q1_END, Q2_START = 18 * 60.0, 25 * 60.0
Q2_END, Q3_START = 40 * 60.0, 48 * 60.0


def field(n, best=80.0):
    """Cars 0..n-1 that each set one lap in Q1, 0.1 s apart."""
    q = Qualifying(range(n))
    for car in range(n):
        q.lap(200.0 + car, car, best + 0.1 * car)
    return q


def run_all(q, cars, starts=(0.0, Q2_START, Q3_START)):
    """Car order = speed in every segment."""
    for start in starts:
        for i, car in enumerate(cars):
            if start == 0.0 or car in q.running:
                q.lap(start + 200 + i, car, 80 + 0.1 * i)
    q.finish()


# ---------------------------------------------------------------- qualifying

def melbourne(q):
    for k, start in enumerate((0.0, Q2_START, Q3_START)):
        laps = [(car, 75 + times[k]) for car, times in MELBOURNE.items() if len(times) > k]
        for i, (car, lap) in enumerate(reversed(laps)):
            assert q.lap(start + 200 + i, car, lap)
    q.finish()


def test_melbourne_2025_comes_out_as_published():
    q = Qualifying(MELBOURNE, season_rules(2025).qualifying)
    melbourne(q)
    assert q.classification() == (tuple(MELBOURNE)[:19], (87,))


def test_twenty_two_cars_lose_six_and_six():
    q = Qualifying(range(22), season_rules(2026).qualifying)
    for car in range(22):
        q.lap(200.0 + car, car, 80 + 0.1 * car)
    q.advance(Q2_START)
    assert q.segment == "Q2" and q.running == tuple(range(16))
    for car in range(16):
        q.lap(Q2_START + 200 + car, car, 80 + 0.1 * car)
    q.advance(Q2_END + 7 * 60)
    assert q.segment == "Q3" and q.running == tuple(range(10)) and q.remaining == 13 * 60


def test_a_lap_begun_before_the_flag_counts_and_one_begun_after_does_not():
    q = field(20)
    assert q.lap(Q1_END + 79, 19, 79.5)
    assert not q.lap(Q1_END + 90, 18, 79.0)
    q.advance(Q2_START)
    assert 19 in q.running and 18 not in q.running


def test_times_are_wiped_after_each_segment():
    q = field(20)
    q.lap(Q2_START + 100, 14, 90.0)
    q.finish()
    assert q.classification().classified[0] == 14


def test_equal_times_go_to_whoever_was_first():
    q = Qualifying([0, 1])
    q.lap(100, 1, 80.0)
    q.lap(101, 0, 80.0)
    q.finish()
    assert q.classification().classified == (1, 0)


def test_cars_without_a_time_are_ordered_by_how_far_they_got():
    q = field(20)
    q.advance(Q2_START)
    for car in range(10):
        q.lap(Q2_START + 200 + car, car, 79 + 0.1 * car)
    q.left_pits(Q2_START + 300, 13)
    q.began_lap(Q2_START + 310, 14)
    assert not q.lap(Q2_START + 400, 12, 78.0, valid=False)
    q.finish()
    assert q.classification().classified[10:] == (12, 14, 13, 10, 11, 15, 16, 17, 18, 19)


def test_a_deleted_lap_leaves_the_next_best():
    q = Qualifying([0, 1])
    q.lap(100, 0, 78.0)
    q.lap(150, 1, 80.0)
    q.lap(200, 0, 81.0)
    q.delete_lap(0, 100)
    with pytest.raises(ValueError, match="no lap"):
        q.delete_lap(0, 100)
    q.finish()
    assert q.classification().classified == (1, 0)


@pytest.mark.parametrize("wet, unclassified", [(False, (3, 2)), (True, (3,))])
def test_slower_than_107_percent_or_no_time_is_not_classified(wet, unclassified):
    q = Qualifying(range(4), practice=(3, 2, 1, 0), wet=wet)
    for car, lap in enumerate((100.0, 106.9, 107.1)):
        q.lap(200 + car, car, lap)
    q.finish()
    assert q.classification().unclassified == unclassified


def test_a_red_flag_keeps_the_track_time_and_spoils_laps_in_progress():
    q = Qualifying([0, 1])
    q.red_flag(1000)
    assert not q.lap(1010, 0, 80.0)
    assert q.remaining == 80
    q.resume(1500)
    assert q.remaining == 80
    assert not q.lap(1510, 0, 80.0)
    assert q.lap(1640, 1, 80.0)  # begun at 1560, flag at 1580


def test_a_segment_that_is_not_restarted_goes_to_the_break():
    q = field(20)
    q.red_flag(1000)
    q.resume(1200, again=False)
    assert not q.lap(1290, 19, 70.0)
    q.advance(1200 + 7 * 60)
    assert q.segment == "Q2" and 19 not in q.running


def test_a_session_that_ends_early_keeps_the_order_reached():
    q = field(20)
    q.finish()
    assert q.classification().classified == tuple(range(20))


def test_a_disqualified_car_is_last():
    q = field(4)
    q.disqualify(0)
    q.finish()
    assert q.classification() == ((1, 2, 3), (0,))


def test_bad_events_are_refused():
    q = field(4)
    with pytest.raises(ValueError, match="runs back"):
        q.advance(10)
    with pytest.raises(ValueError, match="not entered"):
        q.lap(900, 9, 80.0)
    with pytest.raises(ValueError, match="lap time"):
        q.lap(900, 1, float("nan"))
    with pytest.raises(ValueError, match="still running"):
        q.classification()


# ---------------------------------------------------------------- grid

@pytest.mark.parametrize("penalties, back, slots", [
    ({}, (), (0, 1, 2, 3, 4)),
    ({0: 3}, (), (1, 2, 3, 0, 4)),
    ({1: 3, 2: 2}, (), (0, 3, 4, 1, 2)),     # both to fifth: the slower one keeps it
    ({3: 10}, (), (0, 1, 2, 4, 3)),          # past the end: moved up to the last free slot
    ({0: 16, 4: 1}, (), (1, 2, 3, 4, 0)),    # more than 15: behind all others
    ({}, (2, 1), (0, 3, 4, 1, 2)),
])
def test_grid_penalties(penalties, back, slots):
    assert form_grid(Classification((0, 1, 2, 3, 4), ()), penalties, back).slots == slots


def test_unclassified_withdrawn_and_pit_lane_cars():
    grid = form_grid(Classification((0, 1, 2, 3), (4, 5)), {0: 20}, pit_lane=(1,), withdrawn=(2,), refused=(5,))
    assert grid == ((None, 3, 0, 4), (1,))
    with pytest.raises(ValueError, match="unknown"):
        form_grid(Classification((0,), ()), {7: 3})


# ---------------------------------------------------------------- parc ferme

SETUP = {"front_wing": 20, "rear_wing": 30, "ride_height": 35, "fuel": 5, "compound": 0}


def weekend(season=2025, **details):
    w = Weekend(season, {0: "A", 1: "A", 2: "B", 3: "B"}, laps=50, **details)
    for car in w.team_of:
        w.set_up(car, SETUP)
    return w


def test_the_set_up_is_free_until_the_car_goes_out():
    w = weekend()
    q = w.start_qualifying()
    q.left_pits(10, 0)
    assert w.set_up(1, SETUP | {"rear_wing": 31}) == set()
    assert w.set_up(0, SETUP | {"rear_wing": 31, "fuel": 110, "front_wing": 21}) == {"rear_wing"}
    q.finish()
    assert w.grid().pit_lane == (0,)


def test_a_car_that_stays_in_is_locked_when_the_first_segment_ends():
    w = weekend()
    q = w.start_qualifying()
    q.advance(Q1_END - 1)
    assert not w.set_up(3, SETUP | {"ride_height": 36})
    q.advance(Q1_END)
    assert w.set_up(3, SETUP) == {"ride_height"}


def test_strict_parc_ferme_refuses_and_changes_nothing():
    w = weekend(strict=True)
    w.start_qualifying().finish()
    with pytest.raises(ParcFermeBreach, match="rear_wing"):
        w.set_up(0, {n: v for n, v in SETUP.items() if n != "rear_wing"})
    assert w.setups[0] == SETUP and not w.pit_lane["race"]


def test_cooling_may_change_once_the_climate_does():
    w = weekend()
    w.start_qualifying().finish()
    w.parc_ferme.climate_change()
    assert not w.set_up(0, SETUP | {"cooling": 2})


def test_melbourne_2025_pit_lane_starts():
    w = Weekend(2025, {car: car for car in MELBOURNE}, laps=58)
    melbourne(w.start_qualifying())
    for car in (30, 87):  # Lawson and Bearman were changed in parc ferme
        w.set_up(car, SETUP)
    grid = w.grid()
    assert grid.pit_lane == (30, 87) and grid.slots[:17] == tuple(MELBOURNE)[:17]


@pytest.mark.parametrize("season, before, after", [
    (2022, {"sprint"}, {"race"}), (2023, {"sprint", "race"}, {"race"}), (2025, {"sprint"}, set())])
def test_what_a_breach_costs_on_a_sprint_weekend(season, before, after):
    w = weekend(season, sprint_laps=20)
    while w.next_session != "sprint":
        w.start_qualifying().finish()
    w.set_up(0, SETUP | {"rear_wing": 1})
    assert {n for n, cars in w.pit_lane.items() if 0 in cars} == before
    w.finish("sprint", range(4), [20] * 4)
    w.set_up(1, SETUP | {"rear_wing": 1})  # 2024 on: open again until the main qualifying
    assert {n for n, cars in w.pit_lane.items() if 1 in cars} == after


# ---------------------------------------------------------------- weekend

def test_a_weekend_from_qualifying_to_points():
    w = weekend(2024)
    run_all(w.start_qualifying(), (2, 0, 1, 3))
    assert w.grid(penalties={2: 1}).slots == (0, 2, 1, 3)
    assert w.finish("race", (0, 1, 2, 3), {0: 50, 1: 50, 2: 49, 3: 10}, fastest_lap=2) == {0: 25, 1: 18, 2: 16}
    assert w.next_session is None


def test_in_2022_the_sprint_sets_the_grid_of_the_race():
    w = weekend(2022, sprint_laps=20)
    run_all(w.start_qualifying(), (0, 1, 2, 3))
    w.finish("sprint", (3, 2, 1, 0), {0: 2, 1: 20, 2: 20, 3: 20})
    assert w.grid().slots == (3, 2, 1, 0)


def test_from_2023_the_sprint_has_its_own_qualifying():
    w = weekend(2025, sprint_laps=20)
    sprint = w.start_qualifying()
    assert sprint.segment == "SQ1" and sprint.remaining == 12 * 60
    run_all(sprint, (1, 0, 2, 3), starts=(0.0,))
    assert w.grid("sprint").slots == (1, 0, 2, 3)
    w.finish("sprint", (1, 0, 2, 3), [20] * 4)
    run_all(w.start_qualifying(), (3, 2, 1, 0))
    assert w.grid().slots == (3, 2, 1, 0)
    w.finish("race", (1, 0, 2, 3), [50] * 4)
    assert w.points() == {1: 33, 0: 25, 2: 21, 3: 17}


def test_sessions_run_in_order_and_qualifying_can_be_cancelled():
    w = weekend()
    with pytest.raises(ValueError, match="next session"):
        w.finish("race", range(4), [50] * 4)
    with pytest.raises(ValueError, match="pass an order"):
        w.grid()
    w.cancel_qualifying()
    assert w.grid(order=(2, 0, 1, 3)).slots == (2, 0, 1, 3)
    assert w.finish("race", range(4), [50] * 4)[0] == 25
