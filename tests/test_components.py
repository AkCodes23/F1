"""Parts of the power unit over a season: limits, wear, penalties and old engines (race/components.py, sim/engine_age.py)."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim import season as command
from f1sim.race.components import Fitted, Parts, Use, load_parts, parts_file, places, save_parts
from f1sim.race.season import CALENDAR_2025, Entry, load
from f1sim.race.sessions import RaceOutcome, TimedLap
from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import ENGINE, Damage
from f1sim.sim.dynamics import COND
from f1sim.sim.engine_age import USUAL_RPM, EngineAge
from f1sim.sim.ride import Ride

ICE = 0


def season(stress=1.0, broken=()):
    """Every round of the calendar, with one car. Returns the penalties by round and the parts at the end."""
    parts, lost, now = Parts(1), {}, None
    for r in CALENDAR_2025:
        (now,), penalty = parts.before(r.number, r.sprint)
        lost |= {r.number: penalty[0]} if penalty else {}
        parts = parts.record(Use(r.number, r.sprint, (stress,), (r.number in broken,)))
    return lost, now


def test_an_ordinary_season_stays_within_the_limits():
    lost, now = season()
    assert not lost and now.used == (4, 4, 4, 4, 2, 2, 8)


def test_hard_use_or_broken_engines_cost_places():
    assert sum(season(stress=2.0)[0].values()) >= 40  # four kinds, and the exhausts
    assert season(stress=1.4)[1].used[ICE] > 4
    lost, now = season(broken=(3, 4, 5, 9))
    assert now.used[ICE] > 4 and 10 in lost.values()


def test_the_first_part_too_many_costs_ten_places_and_the_next_five():
    full = Fitted((4, 4, 4, 4, 2, 2, 8))
    ones = lambda **more: replace(full, used=tuple(u + more.get(f"k{i}", 0) for i, u in enumerate(full.used)))
    assert places(full, full) == 0
    assert places(full, ones(k0=1)) == 10 and places(ones(k0=1), ones(k0=2)) == 5
    assert places(full, ones(k0=1, k1=1, k4=1)) == 30
    assert places(Fitted(), replace(Fitted(), used=(2,) * 7)) == 0


def test_weekends_that_are_not_simulated_wear_as_well():
    (early,), _ = Parts(1).before(1)
    (later,), _ = Parts(1).before(3)
    assert early.engine_wear == 0 and later.engine_wear == pytest.approx(2 * 425 / 2900)


def test_parts_come_back_from_their_file_and_a_weekend_that_was_not_saved_is_dropped(tmp_path):
    file = parts_file(tmp_path / "one.json")
    parts = Parts(2).record(Use(1, False, (1.0, 1.1), (False, True)))
    save_parts(parts.record(Use(3, False, (1.0, 1.0), (False, False))), file)
    assert load_parts(file, [1]) == parts
    with pytest.raises(ValueError, match="belong"):
        load_parts(file, [4])
    file.write_text('{"version": 1, "cars": 2, "weekends": [{}]}')
    with pytest.raises(ValueError, match="parts"):
        load_parts(file, [])


class Fake:
    engine_wear, stress, failed = None, (2.5, 1.0, 1.0, 1.0), (False,) * 4

    def __init__(self):
        self.grids, self.wear = [], []

    def qualify(self, track, cars, seconds):
        return [TimedLap(c, 100.0 + c, 90.0 + c) for c in cars]

    def race(self, track, order, laps, seed):
        self.grids.append(tuple(order))
        self.wear.append(self.engine_wear)
        return RaceOutcome(tuple(order), {c: laps for c in order})


@pytest.mark.parametrize("counted", [True, False])
def test_a_season_counts_parts_only_if_asked(tmp_path, monkeypatch, counted):
    monkeypatch.setattr(command, "new_entries", lambda cars: tuple(Entry(f"D{c}", f"T{c // 2}") for c in range(4)))
    fake, file = Fake(), tmp_path / "one.json"
    assert command.main(["new", "--file", str(file), *(["--parts"] if counted else [])]) == 0
    for _ in CALENDAR_2025:
        assert command.main(["next", "--file", str(file)], open_simulator=lambda season: fake) == 0
    assert load(file).next_round is None and parts_file(file).exists() == counted
    if counted:
        assert fake.wear[0] == (0,) * 4 and fake.wear[1][0] > fake.wear[1][1] > 0
        assert any(grid[0] != 0 for grid in fake.grids)  # the fastest, who wears parts out, has to start further back
    else:
        assert fake.wear == [None] * len(fake.wear) and all(grid[0] == 0 for grid in fake.grids)


def test_an_old_engine_is_weaker_and_breaks_sooner():
    damage, age = Damage(seed=1), EngineAge([0.0, 1.0])
    sim = BatchSim(["Monza"], 2, "f1-2025", wearing=True, effects=[damage, age, Ride()])
    cond = np.ones((2, len(COND)))
    age.before(sim, cond, None)
    assert cond[0, COND["power"]] == 1 and cond[1, COND["power"]] == pytest.approx(0.98)
    plain = Damage(seed=1)
    BatchSim(["Monza"], 2, "f1-2025", wearing=True, effects=[plain])
    assert (damage._limit[:, ENGINE] / plain._limit[:, ENGINE]) == pytest.approx([1 / 0.4, 1 / 2.2])
    assert (damage._limit[:, ENGINE + 1:] == plain._limit[:, ENGINE + 1:]).all()


def test_hard_revving_is_stress():
    age = EngineAge([0.0])
    sim = BatchSim(["Monza"], 1, "f1-2025", effects=[age])
    assert age.stress()[0] == 1
    sim.v[0], sim.rpm[0] = 80.0, 1.1 * USUAL_RPM
    for _ in range(40):
        age.after(sim, None, np.array([True]))
    assert age.stress()[0] == pytest.approx(1.1 ** 3)


def test_impossible_numbers_are_refused():
    with pytest.raises(ValueError):
        EngineAge([1.2])
    with pytest.raises(ValueError):
        Use(1, False, (1.0,), (False, False))
    with pytest.raises(ValueError):
        Parts(1, (Use(3, False, (1.0,), (False,)), Use(1, False, (1.0,), (False,))))
