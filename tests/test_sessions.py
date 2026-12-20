"""Running a weekend and the season command, with a fake simulator: who is faster is written down in a list."""
import numpy as np
import pytest

from f1sim import season as command
from f1sim.race import sessions
from f1sim.race.season import CALENDAR_2025, Entry, load
from f1sim.race.sessions import RaceOutcome, TimedLap, run_weekend, start_order, sprint_laps
from f1sim.race.weekend import StartingGrid
from f1sim.viewer.field import Entrant

PLAIN, SPRINT = CALENDAR_2025[0], next(r for r in CALENDAR_2025 if r.sprint)
TEAMS = {c: f"T{c // 2}" for c in range(22)}


class Fake:
    """Car c laps in `pace[c]` seconds, None for a car that never sets a time. Races end as `finish` says, or as they began."""

    def __init__(self, pace, finish=lambda slots: slots):
        self.pace, self.finish, self.segments, self.races = pace, finish, [], []

    def qualify(self, track, cars, seconds):
        self.segments.append((track, cars, seconds))
        # Slowest first and all in one go: the order of the list is not the order of time
        return [TimedLap(c, 100.0 + self.pace[c], self.pace[c]) for c in reversed(cars) if self.pace[c]]

    def race(self, track, order, laps, seed):
        self.races.append((track, order, laps, seed))
        return RaceOutcome(tuple(self.finish(order)), {c: laps for c in order}, order[0])


def test_the_fastest_starts_first_and_slow_cars_go_out_in_each_segment():
    fake = Fake([100 - 0.1 * c for c in range(22)])
    done = run_weekend(fake, PLAIN, TEAMS, laps=5, seed=1)
    assert done.qualifying == tuple(range(21, -1, -1)) == fake.races[0][1]
    assert [len(cars) for _, cars, _ in fake.segments] == [22, 16, 10]
    assert done.number == PLAIN.number and done.sprint is None and done.race.order == done.qualifying


def test_segments_are_short_but_long_enough_for_a_flying_lap():
    fake = Fake([100.0] * 4)
    run_weekend(fake, SPRINT, dict(list(TEAMS.items())[:4]), laps=5, seed=1)
    seconds = [s for _, _, s in fake.segments]
    assert len(seconds) == 6 and all(150 <= s <= 400 for s in seconds)


def test_cars_without_a_time_or_far_too_slow_start_last():
    fake = Fake([None, 120, 100, 101])
    done = run_weekend(fake, PLAIN, {c: c for c in range(4)}, laps=3, seed=1)
    assert done.qualifying[:2] == (2, 3) and set(done.qualifying[2:]) == {0, 1}


def test_nobody_setting_a_time_still_gives_a_race():
    done = run_weekend(Fake([None] * 3), PLAIN, {c: c for c in range(3)}, laps=3, seed=1)
    assert sorted(done.race.order) == [0, 1, 2]


def test_a_lap_begun_after_the_flag_does_not_count():
    class Late(Fake):
        def qualify(self, track, cars, seconds):
            return [TimedLap(0, seconds + 81.0, 80.0), TimedLap(1, seconds + 80.0, 90.0)]
    assert run_weekend(Late([]), PLAIN, {0: "a", 1: "b"}, laps=3, seed=1).qualifying == (1, 0)


def test_a_sprint_weekend_has_its_own_qualifying_and_grid():
    fake = Fake([100, 101, 102, 103], finish=lambda order: order[::-1])
    said = []
    done = run_weekend(fake, SPRINT, {c: c for c in range(4)}, laps=6, seed=1, say=said.append)
    (_, first, short, seed_1), (_, second, full, seed_2) = fake.races
    assert (short, full) == (2, 6) and seed_1 != seed_2
    assert first == second == (0, 1, 2, 3)  # the result of the sprint does not set the grid of the race
    assert done.sprint.order == (3, 2, 1, 0) and done.sprint.sprint and not done.race.sprint
    assert len(said) == 4


def test_a_race_that_had_to_be_ended_is_marked_so():
    class Stuck(Fake):
        def race(self, track, order, laps, seed):
            return RaceOutcome(order, {c: 1 for c in order}, None, stopped=True)
    done = run_weekend(Stuck([90, 91]), PLAIN, {0: "a", 1: "b"}, laps=4, seed=0)
    assert done.race.stopped and done.race.leader_laps == 1 and done.race.planned_laps == 4


def test_pit_lane_starters_go_to_the_back_because_the_race_cannot_start_them_there():
    assert start_order(StartingGrid((2, None, 1), (0,))) == (2, 1, 0)


@pytest.mark.parametrize("laps, short", [(1, 1), (5, 2), (30, 10), (57, 19)])
def test_a_sprint_is_about_a_third_of_the_race(laps, short):
    assert sprint_laps(laps) == short


# ---------------------------------------------------------------- the command

@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Runs the command on one file with the fake. Returns (exit code, what it printed)."""
    entries = tuple(Entry(f"Driver {c}", f"Team {c // 2}") for c in range(4))
    monkeypatch.setattr(command, "new_entries", lambda cars: entries[:cars])
    fake = Fake([90, 91, 92, 93])

    def call(*words, name="one.json"):
        code = command.main([words[0], "--file", str(tmp_path / name), *words[1:]], open_simulator=lambda season: fake)
        out = capsys.readouterr()
        return code, out.out + out.err
    call.file, call.fake = tmp_path / "one.json", fake
    return call


def test_a_season_is_made_continued_and_shown(run):
    assert run("new", "--laps", "4")[0] == 0
    code, text = run("next")
    assert code == 0 and "Australian" in text and "Driver 0" in text
    assert len(load(run.file).rounds) == 1 and run.fake.races[0][2] == 4
    assert run("next", "--laps", "7")[0] == 0 and run.fake.races[2][2] == 7 and load(run.file).laps == 4
    code, text = run("standings")
    assert code == 0 and "Team 0" in text and "58" in text  # two wins and the sprint in Shanghai


def test_a_season_is_never_overwritten(run):
    run("new")
    run("next")
    code, text = run("new")
    assert code == 1 and "exists" in text and len(load(run.file).rounds) == 1


def test_mistakes_give_a_message_and_not_a_traceback(run):
    assert run("next") [0] == 1
    run.file.write_text("{")
    code, text = run("standings")
    assert code == 1 and "one.json" in text
    with pytest.raises(SystemExit):
        run("new", "--laps", "0")


def test_a_whole_season_ends_with_a_champion_and_then_stops(run):
    run("new")
    for _ in CALENDAR_2025:
        assert run("next")[0] == 0
    code, text = run("next")
    assert code == 1 and "over" in text
    assert load(run.file).drivers()[0].points == 23 * 25 + 6 * 8


def test_a_file_that_changed_during_the_race_is_not_overwritten(run):
    run("new")
    race = run.fake.race

    def meanwhile(*args):
        run.fake.race = race
        run("next")
        return race(*args)
    run.fake.race = meanwhile
    code, text = run("next")
    assert code == 1 and "changed" in text and len(load(run.file).rounds) == 1


# ---------------------------------------------------------------- the real adapter, on a road that is only a clock

class ClockSim:
    """Stands in for BatchSim: car i needs `LAPS[i]` seconds a lap and goes off at `OFF[i]` seconds of its first attempt."""
    LAPS, OFF, dt = (80.0, 100.0, 90.0), (None, None, 50.0), 0.05

    def __init__(self, tracks, n_cars, car, effects=()):
        self.n_cars, self.names, self.car = n_cars, tracks, car
        self.t, self.laps, self.off = np.zeros(n_cars), np.zeros(n_cars, dtype=int), np.zeros(n_cars, dtype=bool)
        self.last_lap, self.placed = np.full(n_cars, np.nan), np.zeros(n_cars, dtype=int)

    @property
    def lap_clock(self):
        return self.t - self.laps * np.array(self.LAPS[:self.n_cars])

    def step(self, actions):
        self.t += np.where(self.off, 0.0, self.dt)
        for i in range(self.n_cars):
            if self.OFF[i] and not self.placed[i] and self.t[i] >= self.OFF[i]:
                self.off[i] = True
            if not self.off[i] and self.t[i] >= (self.laps[i] + 1) * self.LAPS[i]:
                self.laps[i], self.last_lap[i] = self.laps[i] + 1, self.LAPS[i]

    def place(self, c, s):
        self.t[c], self.laps[c], self.off[c], self.placed[c] = 0.0, 0, False, self.placed[c] + 1


@pytest.fixture
def clock_road(monkeypatch):
    monkeypatch.setattr("f1sim.sim.batch.BatchSim", ClockSim)
    monkeypatch.setattr(sessions, "_alone", lambda sim, policies, pace: lambda busy: None)
    return sessions.RealSimulator([Entrant("A"), Entrant("B"), Entrant("C")])


def test_each_car_gets_one_timed_lap_and_one_that_went_off_tries_again(clock_road):
    laps = {lap.car: lap for lap in clock_road.qualify("Spa", (0, 1, 2), 270.0)}
    assert [laps[c].seconds for c in range(3)] == [80, 100, 90]
    assert [laps[c].ended for c in range(3)] == pytest.approx([160, 200, 50 + 180], abs=0.11)


def test_who_has_not_begun_a_timed_lap_at_the_flag_gets_none_and_who_has_may_finish_it(clock_road):
    laps = clock_road.qualify("Spa", (0, 1, 2), 90.0)
    assert [(lap.car, lap.seconds) for lap in laps] == [(0, 80)] and laps[0].ended > 90


def test_laps_are_given_the_number_of_the_car_and_not_its_place_in_the_segment(clock_road):
    assert [lap.car for lap in clock_road.qualify("Spa", (2, 0), 270.0)] == [2, 0]
    assert clock_road.qualify("Spa", (), 270.0) == []


def test_models_drive_only_where_they_were_trained_and_on_the_car_they_know():
    model = Entrant("SAC", lambda seen: seen, 0.6, ("Spielberg",))
    real = sessions.RealSimulator([model, Entrant("Rules")])
    assert real.car == "f1-2025" and real._policies("Spielberg") == [model.policy, None]
    assert real._policies("Monza") == [None, None]


def test_drivers_are_found_by_name_also_when_there_are_more_models_by_now(monkeypatch):
    sac, ppo, rules = Entrant("SAC", pace=0.7), Entrant("PPO", pace=0.6), Entrant("Rules")
    monkeypatch.setattr("f1sim.viewer.field.trained_field", lambda: (sac, rules))
    entries = sessions.new_entries()
    assert [e.name for e in entries] == ["SAC", "Rules"] and entries[0].team != entries[1].team
    monkeypatch.setattr("f1sim.viewer.field.trained_field", lambda: (ppo, sac, rules))
    assert sessions.field_of(entries, 0) == (sac, rules)
    monkeypatch.setattr("f1sim.viewer.field.trained_field", lambda: (rules,))
    with pytest.raises(ValueError, match="SAC"):
        sessions.field_of(entries, 0)


def test_rule_based_drivers_come_two_to_a_team_and_keep_their_pace():
    entries = sessions.new_entries(22)
    teams = [e.team for e in entries]
    assert len(set(teams)) == 11 and all(teams.count(t) == 2 for t in teams)
    field = sessions.field_of(entries, 5)
    assert field == sessions.field_of(entries, 5) and field != sessions.field_of(entries, 6)
    assert all(0.92 <= e.pace <= 1 for e in field)


@pytest.mark.parametrize("track", ["MexicoCity", "Spielberg"])
def test_qualify_completes_timed_laps_in_local_air_density(track):
    real = sessions.RealSimulator([Entrant("A", pace=0.97), Entrant("B", pace=0.96)])
    laps = real.qualify(track, (0, 1), 300.0)
    assert {lap.car for lap in laps} == {0, 1}
    assert all(lap.seconds > 50 for lap in laps)
