"""The training pipeline around the learners: the leaner PPO, going on with a run, averaging, choosing, drills and the verdict."""
import copy
import json
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

import torch
from stable_baselines3 import PPO

from f1sim.rl import course, drills, judge, rules, store, train
from f1sim.rl.algorithms import SWITCH_LOG_STD, build
from f1sim.rl.average import Average, driver_net
from f1sim.rl.drills import DRILLS, DrillExam
from f1sim.rl.driver import keep_driver, read_driver
from f1sim.rl.env import F1VecEnv
from f1sim.rl.health import Broken, check, health
from f1sim.rl.quick_ppo import QuickPPO
from f1sim.rl.racing import RACERS, RacingEpisodes
from f1sim.rl.racing_env import RacingVecEnv
from f1sim.rl.resume import keep_learner, learner_file, load_learner, read_learner
from f1sim.sim.dynamics import COND
from f1sim.sim.hands import in_this_air

CAR = "f1-2025-calibrated"


def parameters(model) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in driver_net(model).parameters()])


# ---------------------------------------------------------------- learners


def test_the_leaner_ppo_learns_exactly_what_the_original_learns():
    torch.set_num_threads(1)
    ends = []
    for kind in (PPO, QuickPPO):
        model = kind("MlpPolicy", F1VecEnv(["Spielberg"], 8, seed=3), n_steps=32, batch_size=64, n_epochs=3, target_kl=0.03, seed=5, device="cpu")
        model.learn(3 * 256)
        ends.append((parameters(model), model._n_updates))
    assert torch.equal(ends[0][0], ends[1][0]) and ends[0][1] == ends[1][1]


def test_ppo_learns_nearly_the_same_in_16_bits_and_keeps_its_weights_in_32():
    torch.set_num_threads(1)
    slopes = []
    for half in (False, True):
        model = build("ppo", F1VecEnv(["Spielberg"], 8, seed=3), 5, float, "cpu", upgraded=True)
        model.half, model.calm, rng = half, 0.0, np.random.default_rng(0)
        draw = lambda *size: torch.as_tensor(rng.normal(size=size), dtype=torch.float32)
        seen, acts = model.observation_space.shape[0], model.action_space.shape[0]
        columns = draw(512, seen), draw(512, acts), draw(512) - 3, draw(512), draw(512)
        model._judge(torch.tensor(0.2), *columns)
        slopes.append(torch.cat([p.grad.flatten() for p in model.policy.parameters()]))
        assert all(p.dtype == p.grad.dtype == torch.float32 for p in model.policy.parameters())
    assert not torch.equal(*slopes)
    assert torch.cosine_similarity(*slopes, dim=0) > 0.995
    assert float((slopes[0] - slopes[1]).norm() / slopes[0].norm()) < 0.1


@pytest.mark.parametrize("algo", ["ppo", "apprentice", "fasttd3", "flashsac"])
def test_a_learner_goes_on_where_it_was_kept(algo, tmp_path):
    env = F1VecEnv(["Spielberg"], 4, seed=1)
    first, second = (build(algo, env, seed, float, "cpu", upgraded=True) for seed in (0, 1))
    assert not torch.equal(parameters(first), parameters(second))
    keep_learner(first, tmp_path, "best", budget={"trained": 5.0})
    kept = read_learner(learner_file(tmp_path, "best"), "cpu")
    load_learner(second, kept["learner"], same_run=False)
    assert torch.equal(parameters(first), parameters(second)) and kept["budget"]["trained"] == 5.0


def test_the_average_drives_and_the_learner_keeps_its_own_weights():
    model = build("ppo", F1VecEnv(["Spielberg"], 4), 0, float, "cpu")
    average, start = Average(model), parameters(model)
    average.follow(0.5)
    with torch.no_grad():
        for p in driver_net(model).parameters():
            p.add_(1.0)
    average.follow(0.52)
    with average.driving():
        share = float((parameters(model) - start).mean())
    assert share == pytest.approx(1 - np.exp(-1.0), abs=1e-3)
    assert float((parameters(model) - start).mean()) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------- settings and choice


def test_the_bundle_is_three_settings_in_one():
    given = train.parse(["--upgraded", "--bundle"])
    assert given.steady and given.decay and given.gamma == train.BUNDLE_GAMMA and given.least_spread == 0.1
    plain = train.parse(["--upgraded"])
    assert not plain.steady and plain.gamma == 0.99 and plain.least_spread == 0.0
    with pytest.raises(SystemExit):
        train.parse(["--bundle"])


def marks(crash=0.1, contacts=0.1, attack=0.3, pace=1.1):
    lap = {"track": "Spielberg", "clean": True, "clean_share": 1.0, "flying_s": 60.0 * pace, "reference_s": 60.0}
    return {"laps": [lap], "crash_rate": crash, "contacts": contacts, "passes": 0.0, "skills": attack}


def test_contacts_over_the_mark_lose_and_then_the_drills_count():
    best = lambda *rows: max(range(len(rows)), key=lambda i: train.score_of(rows[i], 0.2))
    assert best(marks(contacts=0.21, attack=1.0), marks(contacts=0.19, attack=0.0, pace=1.5)) == 1
    assert best(marks(attack=0.3), marks(attack=0.4, pace=1.15)) == 1
    assert best(marks(attack=0.3), marks(attack=0.3, pace=1.05)) == 1
    assert best(marks(contacts=0.5), marks(contacts=0.3)) == 1, "none under the mark: the least rough"


class _Marks:
    """An exam with answers that are known beforehand."""

    def __init__(self, *rows):
        self.rows, self.asked = list(rows), []

    def measure_file(self, path, seed=None):
        self.asked.append(seed)
        row = copy.deepcopy(self.rows.pop(0)) | {"starts": 10}
        return row if seed is None else {k: v for k, v in row.items() if k != "laps"}


def test_a_fluke_is_looked_at_again_and_does_not_replace_the_best(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"algo": "ppo", "variant": "default", "stage": None}))
    model = build("ppo", F1VecEnv(["Spielberg"], 4), 0, float, "cpu")
    exam = _Marks(marks(crash=0.2), marks(crash=0.2), marks(crash=0.1), marks(crash=0.4), marks(crash=0.3))
    budget = train.Budget(tmp_path, ["Spielberg"], CAR, 1, 2, exam)
    for steps in range(3):
        budget._evaluate(model, steps)
    assert exam.asked == [None, train.AGAIN_SEED, None, train.AGAIN_SEED, None]
    assert budget.best_row["crash_rate"] == pytest.approx(0.2) and budget.best_row["steps"] == 0


def test_the_driver_that_a_stage_began_with_is_never_its_best(tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"algo": "ppo", "variant": "default", "stage": None}))
    model = build("ppo", F1VecEnv(["Spielberg"], 4), 0, float, "cpu")
    budget = train.Budget(tmp_path, ["Spielberg"], CAR, 1, 2, _Marks(marks(crash=0.1), *[marks(crash=0.3)] * 2), first_best=0.1)
    budget.average = Average(model)
    budget._evaluate(model, 0)
    assert budget.best_row is None and not (tmp_path / "best.zip").exists()
    with torch.no_grad():
        for p in driver_net(model).parameters():
            p.add_(1.0)
    budget.trained = 60.0
    budget.finish(model, 100)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert budget.best_row["steps"] == 100 and manifest["learned"] is False, "worse than at the start, and the run says so"
    own, kept = parameters(model), read_learner(learner_file(tmp_path, "best"), "cpu")["learner"]["parameters"]["policy"]
    mean = torch.cat([budget.average.mean[0].flatten()])
    assert torch.allclose(next(iter(kept.values())).flatten(), mean), "the next stage gets the driver of the exam"
    assert not torch.allclose(own[:len(mean)], mean)


def test_a_stage_that_builds_on_another_is_examined_early(tmp_path, monkeypatch):
    budget = train.Budget(tmp_path, ["Spielberg"], CAR, 40, 2, _Marks())
    seen = []
    monkeypatch.setattr(train, "check", lambda model: None)
    monkeypatch.setattr(budget, "_evaluate", lambda model, steps: seen.append(budget.trained))
    budget.early, budget.next_at = train.EARLY_S, 1200.0
    for budget.trained in (10.0, 61.0, 90.0):
        budget._tick = None
        budget(None, 0)
    assert seen == [61.0]


# ---------------------------------------------------------------- drills


@pytest.fixture(scope="module")
def exam():
    return DrillExam(["Spielberg"], starts=16)


def test_the_rules_only_drive_the_cars_asked_for():
    field = RacingEpisodes("Spielberg", 8, np.random.default_rng(2), CAR, racers=4, rivals=1)
    field.begin()
    assert np.allclose(field.rules.drive()[field._rivals], field.rules.drive(field._rivals), atol=0, rtol=0)
    alone = RacingEpisodes("Spielberg", 2, np.random.default_rng(2), CAR, racers=1, rivals=0)
    alone.begin()
    assert alone.rules is None and alone.by_rules(alone.mine).shape == (2, 2)


def test_the_same_starts_every_time_and_others_with_another_seed(exam):
    first, again, other = (exam._drill([seed, 2], DRILLS["side by side"], None) for seed in (1, 1, 2))
    assert first == again and first != other and first["starts"] == 16


def test_where_the_drills_begin(exam):
    field = exam._field(0, DRILLS["attack"])
    field.begin()
    field.road.braking = field.road.braking[:1]
    drills._attack(field, np.array([0, 1]), np.random.default_rng(0))
    ahead = (field.sim.s[1] - field.sim.s[0]) % field.road.length
    assert 300 < (field.road.braking[0] - field.sim.s[0]) % field.road.length < 600
    assert 0.3 < (ahead - field.sim.car.length) / field.sim.v[0] < 1.0 and field.sim.v[0] == field.sim.v[1]
    pace = np.sqrt(field.rules.pace[1] / drills.TAUGHT_PACE)
    assert 0.94 <= pace <= 0.97


def test_a_car_that_stands_in_the_way_is_hit_by_a_driver_that_looks_nowhere(exam):
    def straight_on(obs):       # full throttle, wheel straight
        return np.tile([0.0, 1.0], (len(obs), 1))
    by_rules, blind = (exam._drill([1, 5], DRILLS["stopped car"], act) for act in (None, straight_on))
    assert blind["done"] < by_rules["done"] and blind["lost"] > by_rules["lost"]


def test_the_table_has_every_drill_beside_the_rules():
    found = {name: {"starts": 300, "done": 0.5, "contacts": 0.01, "lost": 0.1, "metres": 800.0} for name in DRILLS}
    lines = drills.table(found, found).splitlines()
    assert len(lines) == 1 + len(DRILLS) and all(" (50%)" in line for line in lines[1:])


# ---------------------------------------------------------------- verdict


def test_better_needs_three_runs_and_ranges_that_do_not_touch():
    assert judge.better([3, 4, 5], [1, 2, 2.9], more=True) == 1
    assert judge.better([3, 4, 5], [1, 2, 2.9], more=False) == -1
    assert judge.better([3, 4, 5], [1, 2, 3.1], more=True) == 0
    assert judge.better([3, 4], [1, 2], more=True) == 0


def test_the_report_says_what_is_not_shown():
    run = lambda pace: {"pace": pace, "attack: done": 0.2}
    text = judge.report("racing", {"ppo": [run(1.1), run(1.12), run(1.11)], "fasttd3": [run(1.2), run(1.3), run(1.25)],
                                   "flashsac": [run(1.0)], judge.RULES: [run(1.3)]})
    assert "real pole = 1: ppo is better than fasttd3" in text and "No verdict on flashsac" in text
    assert "attack" not in text.split("## What")[1]


def test_the_runs_of_a_stage_are_found_by_name(tmp_path):
    for name in ("racing_ppo", "racing_ppo_s1", "racing_ppo_s2", "racing_ppo_old", "racing_many_ppo"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "last.zip").touch()
    (tmp_path / "racing_ppo_s3").mkdir()
    assert [f.name for f in judge.runs_of("racing", tmp_path)["ppo"]] == ["racing_ppo", "racing_ppo_s1", "racing_ppo_s2"]


# ---------------------------------------------------------------- processes without the learning libraries


@pytest.mark.parametrize("upgraded", [False, True])
@pytest.mark.parametrize("algo", ["ppo", "apprentice", "fasttd3", "flashsac", "sac", "tqc"])
def test_a_driver_in_plain_numpy_does_the_same(algo, upgraded, tmp_path):
    env = F1VecEnv(["Spielberg"], 4, seed=1)
    model, obs = build(algo, env, 0, float, "cpu", upgraded=upgraded), np.random.default_rng(0).normal(0, 2, (500, env.observation_space.shape[0]))
    with torch.no_grad():                       # not the plain start, where offsets and spreads are all 0 and 1
        for name, value in driver_net(model).state_dict(keep_vars=True).items():
            if value.is_floating_point():
                value.copy_(torch.tensor(0.5) if "least" in name else value * 1.1 + (0.3 if value.numel() < 200 else 0.01) * torch.randn_like(value).clamp(-1, 1))
    assert keep_driver(model, tmp_path / "d.npz")
    mine, its = read_driver(tmp_path / "d.npz")(obs), model.predict(obs.astype(np.float32), deterministic=True)[0]
    assert np.abs(mine - its).max() < 1e-4
    assert np.abs(its).std() > 0.01


def test_a_process_of_the_environment_loads_no_learning_library():
    code = ("import sys, f1sim.rl.workers as w, f1sim.rl.racing, f1sim.rl.exam, f1sim.rl.drills, f1sim.rl.driver;"
            "sys.exit(' '.join(m for m in ('torch', 'stable_baselines3', 'gymnasium') if m in sys.modules) or 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ---------------------------------------------------------------- the course


def finished(folder, *models):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({"finished": True}))


def test_every_run_of_the_course_is_one_that_train_accepts_and_its_cars_fill_the_races(tmp_path):
    for k, stage in enumerate(course.STAGES):
        for algo in course.ALGOS:
            if k:
                finished(tmp_path / course.name_of(course.STAGES[k - 1].name, algo, 1))
            given = train.parse(course.arguments(k, algo, 1, ["--gamma", "0.995"], tmp_path))
            cars = train._filling(train.ALGORITHMS[algo][0], given)
            one_race_each = len(given.tracks) * (16 if given.full_grids else RACERS - 1)
            assert given.minutes == 40 and given.steady and cars % one_race_each == 0 and bool(given.full_grids) == bool(k)
            assert abs(cars - train.ALGORITHMS[algo][0]) <= one_race_each / 2 and bool(given.start_from) == bool(k) and given.mirror
            dear = course.DEAR.get(algo)
            assert given.crash_price == (4.0 if algo == "apprentice" else dear if dear and k else 1.0)
            assert given.last_crash_price == (dear if dear and not k else None)
            assert [train.crash_price(given, p) for p in (0.0, 0.2, 0.4, 0.6, 1.0)] == pytest.approx([1, 1, (1 + dear) / 2, dear, dear] if dear and not k else [given.crash_price] * 5)


def test_the_course_goes_on_with_what_was_cut_short_and_leaves_out_what_has_no_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def call(command, **_):
        calls.append(command[3:5])
        if len(calls) == 2:
            finished(tmp_path / "runs" / "drive_ppo")
        else:
            (tmp_path / "runs" / "drive_ppo").mkdir(parents=True)
            learner_file(tmp_path / "runs" / "drive_ppo", "latest").touch()

    assert course.run("drive_ppo", lambda: course.arguments(0, "ppo", 0, []), call=call)
    assert calls == [["--algo", "ppo"], ["--resume", "drive_ppo"]]
    assert not course.run("race_fasttd3", lambda: course.arguments(1, "fasttd3", 0, []), call=call) and len(calls) == 2


def test_the_course_does_not_start_before_the_inputs_are_final(tmp_path, monkeypatch):
    monkeypatch.setattr(course, "READY", False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(course, "run", lambda *_: pytest.fail("a run was started"))
    with pytest.raises(SystemExit, match="not final"):
        course.main(["--algos", "ppo"])


def test_the_trial_changes_only_how_far_ahead_a_driver_looks():
    given = {arm: vars(train.parse(course.trial_arguments(arm, "fasttd3", 0))) for arm in course.TRIAL}
    near, far = given.values()
    assert {name for name in near if near[name] != far[name]} == {"name", "gamma"}
    assert near["steady"] and near["least_spread"] == 0.1 and near["minutes"] == 15 and "aware" in near["extras"]


def test_a_learner_that_broke_is_not_tried_again_and_two_faults_alike_stop_the_course(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(course, "READY", True)
    calls = []

    def call(command, **_):
        calls.append(command[command.index("--name") + 1])
        (tmp_path / "runs" / calls[-1]).mkdir(parents=True)
        store.give_up(tmp_path / "runs" / calls[-1], "weights of the actor are not finite")

    monkeypatch.setattr(course.run, "__defaults__", (course.RUNS, call, None))
    with pytest.raises(SystemExit, match="2 runs ended with .weights of the actor"):
        course.main(["--stages", "drive"])
    assert calls == ["drive_apprentice", "drive_fasttd3"]


@pytest.mark.parametrize("algo", ["ppo", "flashsac", "fasttd3"])
def test_the_health_of_a_learner_is_read_without_changing_it_and_broken_weights_are_found(algo):
    env = F1VecEnv(["Spielberg"], 8, seed=0)
    model = build(algo, env, 0, float, "cpu", upgraded=True)
    if algo == "ppo":
        model.n_steps = 16
        model.rollout_buffer = type(model.rollout_buffer)(16, env.observation_space, env.action_space, n_envs=8)
        model.learn(128)
    else:
        model.settings = replace(model.settings, batch=32, buffer_steps=20, warmup_steps=4)
        rng = np.random.default_rng(0)
        draw = lambda *size: rng.normal(size=size).astype(np.float32)
        for _ in range(8):
            obs = draw(8, model.obs_size)
            model.explore(obs)
            model.observe(obs, np.tanh(draw(8, 2)), draw(8), draw(8, model.obs_size), np.zeros(8, "f"), np.zeros(8, "f"))
            model.learn(0.0)
    luck = torch.get_rng_state()
    found = health(model)
    assert torch.equal(luck, torch.get_rng_state()) and all(np.isfinite(v) for v in found.values()) and "value" in found
    assert max(v for name, v in found.items() if name.startswith("gradient")) > 0
    check(model)
    with torch.no_grad():
        next((model.policy if algo == "ppo" else model.critic).parameters()).view(-1)[0] = float("nan")
    with pytest.raises(Broken):
        check(model)


# ---------------------------------------------------------------- recorded learning steps


@pytest.mark.parametrize("algo", ["ppo", "apprentice", "fasttd3", "flashsac"])
def test_recorded_learning_steps_end_where_plain_ones_do(algo):
    """On the processor nothing is recorded, so there the two must be equal."""
    from f1sim.rl.speed import recording_check
    apart, moved = recording_check(algo, "cuda" if torch.cuda.is_available() else "cpu")
    assert moved > 1e-5 and apart <= (0.05 * moved if torch.cuda.is_available() else 0.0)


def test_a_learning_rate_kept_on_the_card_can_change():
    from f1sim.rl.recorded import ready, set_rate
    weight = torch.nn.Parameter(torch.ones(3))
    optimiser = torch.optim.Adam([weight])
    set_rate(optimiser, 0.5)
    assert optimiser.param_groups[0]["lr"] == 0.5
    ready(optimiser, "cpu")
    kept = optimiser.param_groups[0]["lr"]
    set_rate(optimiser, 0.25)
    assert kept is optimiser.param_groups[0]["lr"] and float(kept) == 0.25


def test_the_lessons_go_on_counting_and_then_fade():
    model = build("apprentice", F1VecEnv(["Spielberg"], 4), 0, float, "cpu", keep_lessons=2.0)
    block = tuple(torch.rand(2000, n) for n in (model.observation_space.shape[0], 2, 1))
    weights = {}
    for progress in (0.1, 0.3, 0.6):
        model._blocks, model._budget = [block], type("Clock", (), {"progress": progress})
        lesson = model._lesson()
        weights[progress] = float(lesson[2]) if lesson else 0.0
    assert weights == pytest.approx({0.1: 2.0, 0.3: 1.0, 0.6: 0.0})
    model._blocks, model._budget.progress = [block], 0.1
    model._forgotten(*model._lesson()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.policy.parameters())
    assert model.train() is None


def test_recorded_learning_steps_can_be_turned_off(monkeypatch):
    from f1sim.rl.algorithms import _records
    assert _records("cuda") and not _records("cpu")
    monkeypatch.setenv("F1SIM_RECORDED", "0")
    assert not _records("cuda")


@pytest.mark.parametrize("algo", ["ppo", "apprentice", "fasttd3", "flashsac"])
def test_all_learners_try_the_switches_equally_often(algo):
    env = RacingVecEnv(["Spielberg"], 8, CAR, seed=1, extras=("weather", "controls", "flags", "aware"))
    model = build(algo, env, 0, float, "cpu", upgraded=True)
    if algo in ("ppo", "apprentice"):
        spread = model.policy.log_std.exp().tolist()
        assert spread[2:] == pytest.approx([np.exp(SWITCH_LOG_STD)] * 2) and spread[0] > 0.4
        tried = math.erfc(1 / 3 / spread[2] / math.sqrt(2))
    elif algo == "flashsac":
        assert model.settings.switches == 2
        tried = math.erfc(math.atanh(1 / 3) / model.SWITCH_STD / math.sqrt(2))
    else:
        tried = float(np.mean([math.erfc(1 / 3 / s / math.sqrt(2)) for s in np.linspace(0.001, 0.4, 2000)]))
    assert tried == pytest.approx(0.14, abs=0.01)


@pytest.mark.parametrize("wrong", [["--most-contacts", "0.2", "--skills", "flying"], ["--company", "0.2"]])
def test_skills_and_company_that_mean_nothing_are_refused(wrong):
    with pytest.raises(SystemExit):
        train.parse(["--racing", *wrong])


def test_a_car_with_less_grip_is_felt_but_not_left_behind_for_the_next_drill():
    exam = DrillExam(["Spielberg"], starts=8, drills=("little grip", "much grip", "cold tyres", "hot tyres", "worn tyres"), extras=("aware",))
    found = exam.measure(None)
    assert found["little grip"]["metres"] < found["much grip"]["metres"] and found["little grip"]["lost"] <= 0.25
    field = exam._made[("Spielberg", 8, 1, 0)]
    assert (field._grip_scale == 1).all() and (field.sim.cond[:, COND["grip_front"]] == 1).all()


def test_a_drill_plans_for_the_usual_air_whatever_day_it_is(monkeypatch):
    """Else the rule driver would follow another plan after another drill, and a new one takes minutes to work out."""
    exam, planned = DrillExam(["Spielberg"], starts=4, drills=("side by side",), extras=("aware", "weather")), []
    real = rules.plan_for
    monkeypatch.setattr(rules, "plan_for", lambda name, car, *more: planned.append(car) or real(name, car, *more))
    field = exam._field(0, DRILLS["side by side"])
    usual = in_this_air(field.sim, rules.LINE_AIR_STEP)
    assert planned and set(planned) == {usual}
    planned.clear()
    exam.measure(lambda obs: np.zeros((len(obs), 2)))
    assert not planned, "nothing is planned while an exam runs"


def test_a_budget_in_steps_does_not_look_at_the_clock(tmp_path, monkeypatch):
    budget = train.Budget(tmp_path, ["Spielberg"], "f1-2025-calibrated", 15, 5, step_marks=(), all_steps=1000)
    looked = []
    budget._evaluate = lambda model, steps: looked.append(steps)
    monkeypatch.setattr(train, "check", lambda model: None)
    at = [steps for steps in range(100, 1300, 50) if not budget(None, steps)]      # it begins with step 100, as a learner of Stable-Baselines3 does
    assert at[0] == 1100 and looked[:5] == [100, 300, 500, 700, 900]
    assert budget.state()["_from_step"] == 100


def test_the_trial_can_be_shared_out_in_runs_of_equal_steps(capsys):
    course.main(["--trial", "--only", "trial_far_flashsac_s2", "--list"])
    assert capsys.readouterr().out.splitlines()[1:] == ["trial_far_flashsac_s2"]
    near, far = (train.parse(course.trial_arguments(arm, "flashsac", 2)) for arm in course.TRIAL)
    assert near.steps == far.steps == round(0.375 * course.STEPS["flashsac"]) and near.gamma != far.gamma
    with pytest.raises(SystemExit):
        course.main(["--trial", "--only", "nobody"])


def test_the_quicker_variance_on_a_processor_is_the_same():
    from f1sim.rl.parallel import _Norm
    x = torch.randn(2, 500, 7) * 3 + 5
    norm = _Norm(2, 7)
    out = norm(x, True)
    var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
    assert torch.allclose(out, (x - mean) * torch.rsqrt(var + 1e-5), atol=1e-4)


def test_one_rare_return_does_not_make_all_rewards_of_flashsac_small():
    from types import SimpleNamespace

    from f1sim.rl.parallel import FlashSAC, Settings

    agent = SimpleNamespace(settings=Settings(), device="cpu", _return=torch.zeros(1), _count=0.0, _mean=0.0, _var=1.0)
    usual, odd = torch.linspace(0.0, 0.08, 50), torch.zeros(50)
    odd[0] = -28.0
    for step in range(3000):
        FlashSAC._track_statistics(agent, None, usual + (odd if step == 1500 else 0.0), torch.zeros(50))
    assert 7.0 < float(FlashSAC._scale(agent)) * agent.settings.value_range[1] < 14.0      # returns reach 8; before, 28


def test_flashsac_heads_one_after_the_other_give_the_same_numbers():
    """The quick path of processors (_Norm.of_head) is the written-out normalisation, in values, gradients and memory."""
    from f1sim.rl.parallel import _Norm

    torch.manual_seed(0)
    plain = _Norm(2, 7).double()
    with torch.no_grad():
        plain.scale.uniform_(0.5, 2.0)
        plain.shift.normal_()
    quick = copy.deepcopy(plain)
    x = torch.randn(2, 64, 7, dtype=torch.float64) * 3 + 1
    weight = torch.randn_like(x)
    for training in (True, False):
        ours, theirs = x.clone().requires_grad_(), x.clone().requires_grad_()
        a = plain(ours, training)
        b = torch.stack([quick.of_head(theirs[head], head, training) for head in range(2)])
        torch.testing.assert_close(a, b)
        for net, out in ((plain, a), (quick, b)):
            net.zero_grad()
            (out * weight).sum().backward()
        torch.testing.assert_close(ours.grad, theirs.grad)
        for name in ("scale", "shift"):
            torch.testing.assert_close(getattr(plain, name).grad, getattr(quick, name).grad)
        for name in ("mean", "var"):
            torch.testing.assert_close(getattr(plain, name), getattr(quick, name))


def test_skills_count_up_to_what_the_plan_asks_for():
    from f1sim.rl.drills import share_of_goals
    assert share_of_goals({"attack": 0.05, "defend": 0.8}) == pytest.approx(0.75)
    assert share_of_goals({"attack": 0.3, "defend": 0.9, "broken wing": 1.0}) == 1.0
    assert share_of_goals({"attack": 0.04, "side by side": 0.86, "defend": 0.78}) > share_of_goals({"attack": 0.01, "side by side": 0.93, "defend": 0.78})


def test_in_a_later_stage_the_average_does_not_forget_its_start_at_once():
    model = build("ppo", F1VecEnv(["Spielberg"], 4), 0, float, "cpu")
    fresh, later = Average(model), Average(model, builds_on=True)
    with torch.no_grad():
        for p in driver_net(model).parameters():
            p.add_(1.0)
    begin = [m.clone() for m in later.mean]
    for average in (fresh, later):
        average.follow(0.002)
    moved = [max(float((m - b).max()) for m, b in zip(average.mean, begin)) for average in (fresh, later)]
    assert moved[0] > 0.99 and moved[1] == pytest.approx(1 - np.exp(-0.1), abs=1e-3)
