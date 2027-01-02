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
    monkeypatch.setattr("f1sim.rl.train.check", lambda model: None)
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
    assert len(tracks) == 21 and {"Monaco", "Singapore", "Jeddah", "Baku", "Shanghai", "Miami"} <= set(tracks)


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


def test_final_runs_go_side_by_side_if_memory_allows_and_one_at_a_time_if_not():
    jobs = [tune.job(a, "default", a, "final", 40) for a in ALGORITHMS]
    assert tune.groups(jobs, free_gb=40.0) == [jobs]
    assert tune.groups(jobs, free_gb=9.0) == [[j] for j in jobs], "groups of different sizes would not share one load"
    assert tune.free_memory_gb() > 0


def test_racing_runs_have_the_computer_to_themselves_however_much_memory_is_free():
    jobs = [tune.job(a, "default", a, "final", 40, tune.EXPERIMENTS["racing"]) for a in ALGORITHMS]
    assert tune.groups(jobs, free_gb=1000.0) == [[j] for j in jobs]


def test_learners_from_memory_see_as_much_data_per_step_as_the_parallel_ones():
    """With 64 cars and batches of 256 on the processor they saw 165 thousand steps in 6 minutes, the others millions."""
    from f1sim.rl import algorithms
    from f1sim.rl.parallel import AGENTS
    for algo in ("sac", "tqc"):
        cars, on_gpu = ALGORITHMS[algo]
        assert on_gpu and cars >= 512
        assert algorithms.ON_GPU["batch_size"] * algorithms.ON_GPU["gradient_steps"] / cars >= 8
    assert set(AGENTS) == {"flashsac", "fasttd3"}


def test_growth_of_the_page_file_counts_only_while_the_disk_has_room():
    assert tune.page_file_growth_gb(disk_free_gb=20.0) == 5.0
    assert tune.page_file_growth_gb(disk_free_gb=6.0) == 1.0
    assert tune.page_file_growth_gb(disk_free_gb=3.0) == 0.0


def test_the_racing_round_is_the_same_for_all_and_its_cars_fill_the_races():
    from f1sim.rl.algorithms import ALGORITHMS as known
    from f1sim.rl.racing import RACERS
    args = parse(tune.job("sac", "fast", "racing", "final", 40, tune.EXPERIMENTS["racing"]))
    assert args.racing and args.car == "f1-2025-calibrated"
    assert all(cars % (len(args.tracks) * (RACERS - 1)) == 0 for cars, _ in known.values())
    assert not parse(tune.job("sac", "fast", "many_circuits", "final", 40, tune.EXPERIMENTS["many_circuits"])).racing


def test_a_model_whose_learning_rate_falls_can_be_saved_while_its_circuits_run_in_other_processes(tmp_path):
    """The schedule is saved with the model. It must not drag the processes of the racing environment along."""
    import threading
    import cloudpickle
    processes = threading.Lock()   # cannot be pickled either
    budget = Budget(tmp_path, ["Spielberg"], "f1", 40, 20, exam=processes)
    budget.on_progress = budget.on_best = lambda _: processes
    budget.trained = 20 * 60
    schedule = budget.decayed(1e-3)
    assert cloudpickle.loads(cloudpickle.dumps(schedule))(1.0) == pytest.approx(schedule(1.0)) == pytest.approx(5e-4)
    assert budget.exam is processes and budget.on_progress and budget.on_best, "saving must not change the running budget"


def test_a_later_stage_begins_with_the_rate_that_the_one_before_ended_with(tmp_path):
    from f1sim.rl.algorithms import FINAL_RATE_SHARE, LATER_RATE, RISE, WAIT, later_share
    assert later_share(0.0) == later_share(1.0) == pytest.approx(FINAL_RATE_SHARE) and later_share(WAIT) == FINAL_RATE_SHARE and later_share(RISE) == LATER_RATE == max(map(later_share, [k / 100 for k in range(101)]))
    budget = Budget(tmp_path, ["Spielberg"], "f1", 10.0, 5)
    schedule = budget.decayed(1e-3)
    assert schedule(1.0) == 1e-3
    budget.builds_on = True
    assert schedule(1.0) == pytest.approx(1e-3 * FINAL_RATE_SHARE)
