"""The weekend of the eight teams: practice, set-ups, tyre sets, qualifying on a shared road (docs/TEAMS.md)."""
import json

import numpy as np
import pytest

from f1sim import season as command
from f1sim.car.condition_params import HARD, MEDIUM, SOFT
from f1sim.race.points import QualifyingFormat
from f1sim.race.practice import Practice, PracticeParams
from f1sim.race.roster import driver_gaps, field_cars
from f1sim.race.season import Round, load
from f1sim.race.sessions import RaceOutcome, new_entries, run_weekend
from f1sim.race.team_weekend import FINAL_CARS, TeamSimulator, team_pace
from f1sim.race.trail import Trail
from f1sim.race.tyre_sets import FOR_QUALIFYING, FOR_SPRINT, TyreSet, TyreSets

TEAM_OF = {c: entry.team for c, entry in enumerate(new_entries(16))}


def test_more_practice_finds_better_wings_and_never_the_perfect_ones():
    errors = []
    for sessions in (0, 1, 3):
        found = []
        for seed in range(12):
            work = Practice.__new__(Practice)
            work.params, work.cars = PracticeParams(), field_cars(16)
            work._rng, work.least = np.random.default_rng(seed), -1.0
            work.bend, work.unsure = np.full(8, 0.6), np.full(8, 0.2)
            work.belief = work._rng.normal(0, 0.2, 8)
            found += [s.front_wing for s in work.run(sessions)]
        errors.append(np.std(found))
    assert errors[0] > errors[1] > errors[2] > 0.01


def test_both_cars_of_a_team_get_the_wings_that_it_found():
    setups = Practice("Monza", field_cars(16), seed=1).run(1)
    assert len(setups) == 16 and all(setups[c] == setups[c + 8] for c in range(8))
    assert len({s.front_wing for s in setups}) > 4


def test_twenty_cars_are_scaled_to_sixteen():
    assert QualifyingFormat(final_cars=FINAL_CARS).eliminated(16) == (4, 4)


def test_the_least_worn_set_is_taken_and_a_worn_out_one_is_not_kept():
    sets = TyreSets(1, {SOFT: 1, MEDIUM: 1})
    sets.left[0].append(TyreSet(SOFT, 0.1, 0.1, 3))
    assert sets.take(0, SOFT).wear == 0 and sets.take(0, SOFT).wear == 0.1 and sets.take(0, SOFT) is None
    assert sets.counts(0)[:3] == [0, 1, 0] and sets.new(0, MEDIUM) == 1


def test_sets_go_back_before_the_main_qualifying_of_a_sprint_weekend():
    sets = TyreSets(2, FOR_SPRINT)
    assert sum(sets.counts(0)[:3]) == 11
    sets.restrict(FOR_QUALIFYING[True])
    assert sum(sets.counts(0)[:3]) == 8 and sets.counts(1)[HARD] == 1


def test_a_driver_is_slower_than_the_other_by_the_measured_gap():
    pace, gaps = team_pace(), driver_gaps(16)
    assert pace.max() == pytest.approx(0.985) and np.allclose((pace.max() - pace) * 0.26 * 100, gaps - gaps.min(), atol=1e-9)


def test_a_car_that_is_far_behind_drives_faster_than_the_queue_and_a_close_one_slower():
    trail = Trail(1000.0, 200)
    trail.leave(np.array([500.0]), np.array([50.0]), now=10.0, dt=0.05)
    share = trail.share(np.array([499.0]), now=11.0, wanted_s=1.4)[0], trail.share(np.array([499.0]), now=13.0, wanted_s=1.4)[0]
    assert share[0] < 1 < share[1] and trail.share(np.array([100.0]), 11.0, 1.4)[0] > 1.3


@pytest.fixture(scope="module")
def sprint():
    """A weekend with a sprint: segments of a quarter of their length, races of one lap that nobody drives."""
    class Quick(TeamSimulator):
        def race(self, track, order, laps, seed):
            return RaceOutcome(tuple(order), {c: laps for c in order})
    simulator, said = Quick(share=0.25), []
    done = run_weekend(simulator, Round(11, "Test", "Spielberg", "2025-06-29", True), TEAM_OF, 6, 3, said.append)
    return simulator, done, said


def test_a_sprint_weekend_has_two_contests_and_one_practice_before_the_first(sprint):
    simulator, done, said = sprint
    assert [text.split(": ")[1] for text in said] == ["sprint qualifying", "sprint", "qualifying", "race"]
    assert set(simulator.contests) == {"sprint_qualifying", "qualifying"}
    assert sorted(done.qualifying) == list(range(16)) and done.race.order == done.qualifying


def test_sprint_qualifying_is_driven_on_medium_tyres_until_the_last_segment(sprint):
    kinds = {}
    for run in sprint[0].contests["sprint_qualifying"].runs:
        kinds.setdefault(run.segment, set()).add(run.tyres.compound)
    assert kinds == {"SQ1": {MEDIUM}, "SQ2": {MEDIUM}, "SQ3": {SOFT}}


def test_each_segment_has_the_cars_that_are_left(sprint):
    runs = sprint[0].contests["qualifying"].runs
    cars = [len({r.car for r in runs if r.segment == name}) for name in ("Q1", "Q2", "Q3")]
    assert 14 <= cars[0] <= 16 and cars[1] <= 12 and 1 <= cars[2] <= 8


def test_nobody_starts_from_the_pit_lane_for_set_ups_that_were_allowed(sprint):
    simulator = sprint[0]
    assert len(simulator.setups) == 16 and simulator._work.unsure.max() < 0.2


def test_the_season_command_opens_the_teams_and_old_files_have_none(tmp_path):
    file = tmp_path / "teams.json"
    assert command.main(["new", "--file", str(file), "--teams", "--laps", "2"]) == 0
    season = load(file)
    assert season.teams and isinstance(command.open_real(season), TeamSimulator)
    data = json.loads(file.read_text())
    del data["teams"]
    file.write_text(json.dumps(data))
    assert not load(file).teams
    assert command.main(["new", "--file", str(tmp_path / "x.json"), "--teams", "--cars", "10"]) == 1
