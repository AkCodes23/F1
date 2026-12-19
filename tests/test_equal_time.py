"""Every algorithm gets the same time to tune and the same time to train."""
import json

import pytest

from f1sim.rl import tune
from f1sim.rl.algorithms import ALGORITHMS, VARIANTS
from f1sim.rl.store import forget_models, is_finished, keep_model, newest_model, write_manifest
from f1sim.rl.train import FINAL_MINUTES, TUNING_MINUTES, Budget, parse


def test_every_algorithm_tries_the_same_number_of_variants():
    assert set(VARIANTS) == set(ALGORITHMS)
    assert {len(v) for v in VARIANTS.values()} == {5}
    for variants in VARIANTS.values():
        assert "default" in variants
        assert len({json.dumps(v, sort_keys=True) for v in variants.values()}) == 5


def test_the_two_stages_have_fixed_lengths():
    assert (TUNING_MINUTES, FINAL_MINUTES) == (15, 40)
    assert parse(["--stage", "tuning"]).minutes == 15 and parse(["--stage", "final"]).minutes == 40
    assert parse([]).minutes == 40
    for wrong in (["--minutes", "41"], ["--stage", "final", "--minutes", "39"], ["--minutes", "0"]):
        with pytest.raises(SystemExit):
            parse(wrong)


def test_no_training_can_be_given_more_than_the_limit(tmp_path):
    with pytest.raises(ValueError, match="40"):
        Budget(tmp_path, ["Spielberg"], "f1", 60, 10)


def test_training_stops_when_the_time_is_used_up(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("f1sim.rl.train.time.perf_counter", lambda: now[0])
    budget = Budget(tmp_path, ["Spielberg"], "f1", 15, 15)
    monkeypatch.setattr(budget, "_evaluate", lambda model, steps: now.__setitem__(0, now[0] + 100))  # not counted
    steps = 0
    while budget(None, steps):
        now[0] += 1.0
        steps += 1
    assert steps == 15 * 60


def _run(root, name, rows, finished=True):
    (root / name).mkdir()
    write_manifest(root / name, finished=finished)
    lines = [{"minutes": i, "crash_rate": crash, "laps": [{"track": "Spielberg", "clean": lap is not None, "flying_s": lap}]}
             for i, (crash, lap) in enumerate(rows)]
    (root / name / "progress.jsonl").write_text("\n".join(map(json.dumps, lines)))


def test_the_best_variant_wins_by_the_same_score_training_uses(tmp_path):
    for k, variant in enumerate(VARIANTS["sac"]):
        _run(tmp_path, tune.run_name("sac", variant), [(1.0, None), (0.0, 80.0 + k if k != 3 else 70.0), (0.9, None)])
    assert tune.winner("sac", tmp_path) == list(VARIANTS["sac"])[3]


def test_an_unfinished_round_has_no_winner(tmp_path):
    _run(tmp_path, tune.run_name("sac", "default"), [(0.0, 80.0)])
    with pytest.raises(FileNotFoundError):
        tune.winner("sac", tmp_path)


def test_a_variant_that_was_cut_short_does_not_count(tmp_path):
    for variant in VARIANTS["sac"]:
        _run(tmp_path, tune.run_name("sac", variant), [(0.0, 80.0)], finished=variant != "slow")
    with pytest.raises(FileNotFoundError, match="slow"):
        tune.winner("sac", tmp_path)


def test_every_round_has_one_variant_of_every_algorithm():
    plan = tune.rounds(list(ALGORITHMS))
    assert len(plan) == 5
    for jobs in plan:
        assert [j[j.index("--algo") + 1] for j in jobs] == list(ALGORITHMS)
        assert {parse(j).minutes for j in jobs} == {15}
    names = [j[j.index("--name") + 1] for jobs in plan for j in jobs]
    assert len(set(names)) == len(names) == 5 * len(ALGORITHMS)


def test_every_algorithm_gets_every_experiment_and_never_sees_the_test_circuits():
    for name, extra in tune.EXPERIMENTS.items():
        args = parse(tune.job("ppo", "default", name, "final", 40, extra))
        assert args.minutes == 40 and not set(args.tracks) & set(tune.UNSEEN)
    tracks = parse(tune.EXPERIMENTS["many_circuits"]).tracks
    assert len(tracks) == 14 and {"Monaco", "Singapore", "Jeddah", "Baku"} <= set(tracks)


class _Model:
    def __init__(self, text):
        self.text = text

    def save(self, path):
        path.with_name(path.name + ".zip").write_text(self.text)


def test_models_are_updated_in_place(tmp_path):
    for k in range(3):
        keep_model(_Model(str(k)), tmp_path, "latest")
    keep_model(_Model("good"), tmp_path, "best")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.zip", "latest.zip"]
    assert newest_model(tmp_path).read_text() == "2"
    forget_models(tmp_path)
    assert newest_model(tmp_path) is None


def test_saving_waits_for_a_reader_to_let_go(tmp_path):
    import threading
    keep_model(_Model("old"), tmp_path, "latest")
    reader = open(tmp_path / "latest.zip")
    threading.Timer(0.3, reader.close).start()
    keep_model(_Model("new"), tmp_path, "latest")
    assert (tmp_path / "latest.zip").read_text() == "new"


def test_final_runs_go_side_by_side_if_memory_allows_and_in_two_equal_groups_if_not():
    jobs = [tune.job(a, "default", a, "final", 40) for a in ALGORITHMS]
    assert tune.groups(jobs, free_gb=14.0) == [jobs]
    made = tune.groups(jobs, free_gb=9.0)
    assert sorted(j for g in made for j in g) == sorted(jobs) and [len(g) for g in made] == [4, 3]
    assert all(sum(ALGORITHMS[j[j.index("--algo") + 1]][1] for j in g) == 1 for g in made)
    assert tune.free_memory_gb() > 0


def test_growth_of_the_page_file_counts_only_while_the_disk_has_room():
    assert tune.page_file_growth_gb(disk_free_gb=20.0) == 5.0
    assert tune.page_file_growth_gb(disk_free_gb=6.0) == 1.0
    assert tune.page_file_growth_gb(disk_free_gb=3.0) == 0.0
