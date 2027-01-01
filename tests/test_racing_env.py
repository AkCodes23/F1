"""Small races for training: rl/racing.py and what a racing driver sees, race/sights.py."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from f1sim.race.sights import OTHERS, look, sight_size, sized
from f1sim.rl.racing import CONTACT_COST, PASS_REWARD, RIVAL_PACE, RacingEpisodes
from f1sim.rl.racing_env import RacingVecEnv
from f1sim.rl.passing import HELD_STEPS
from f1sim.sim.batch import observation_size

CAR = "f1-2025-calibrated"
COAST = np.zeros((4, 2))


@pytest.fixture
def field():
    f = RacingEpisodes("Spielberg", 4, np.random.default_rng(0), CAR, racers=4, rivals=0)
    for c in range(4):
        f.spawn(c)
    for c, s in enumerate((200.0, 1000.0, 2400.0, 3400.0)):  # far apart, on the line
        put(f, c, s)
    return f


def put(f, c, s, lateral=None, speed=40.0):
    f.sim.place(c, s, f._line[np.searchsorted(f.sim.tracks[0].s, s)] if lateral is None else lateral, speed)
    f.sections.restart(c)


def test_a_driver_sees_the_car_ahead_and_the_one_behind(field):
    put(field, 0, 200.0, 0.0), put(field, 1, 220.0, 2.0, 45.0)
    seen = field.observe()
    own = observation_size(CAR)
    assert seen.shape == (4, sight_size(CAR)) and np.isfinite(seen).all()
    ahead, behind = seen[0, own:own + 5], seen[1, own + OTHERS // 2:own + OTHERS // 2 + 5]
    assert ahead == pytest.approx(sized(np.array([20.0, 2, 5, 0, 1])), abs=0.04) and (ahead[:3] > 0.05).all()
    assert behind == pytest.approx(sized(np.array([-20.0, -2, -5, 0, 1])), abs=0.04) and (behind[:3] < -0.05).all()
    assert (seen[2, own:own + OTHERS] == 0).all()


def test_a_pass_is_worth_as_much_as_losing_the_place_costs(field):
    put(field, 0, 60.0, 2.5, 45.0), put(field, 1, 61.0, -2.5, 30.0)
    for _ in range(HELD_STEPS + 5):
        before = field._gaps()
        field.sim.step(COAST)
        places = field._for_places(before)
        if places.any():
            break
    assert places.tolist() == [PASS_REWARD, -PASS_REWARD, 0, 0] and field.passes[0] == 1


@pytest.mark.parametrize("touch", [True, False])
def test_a_place_won_by_running_into_the_other_car_counts_for_neither(field, touch):
    put(field, 0, 300.0, 0.0, 50.0), put(field, 1, 305.8 if touch else 312.0, 0.0, 42.0)
    places = np.zeros(4)
    for step in range(HELD_STEPS + 20):
        before = field._gaps()
        field.sim.step(COAST)
        field._touch(field.sim.lateral.copy()) if touch and step < 2 else field._passes.barge(np.zeros((1, 4, 4), dtype=bool))
        if step == 3:
            put(field, 0, field.sim.s[1] - 1.0, 3.0, 46.0)
            before = field._gaps()
        places += field._for_places(before)
    assert places.tolist() == ([0, 0, 0, 0] if touch else [PASS_REWARD, -PASS_REWARD, 0, 0])


def test_who_runs_into_another_car_pays_more_than_who_is_hit(field):
    put(field, 0, 300.0, 0.0, 50.0), put(field, 1, 305.8, 0.0, 42.0)
    for _ in range(4):
        reward, terminated, _ = field.step(COAST)
        if field.hits.any():
            break
    assert field.hits[:2].all() and not terminated.any()
    assert reward[0] < reward[1] - 0.5 * CONTACT_COST and reward[1] < reward[2]


def test_a_quarter_of_the_road_beside_it_may_be_used_but_costs_and_beyond_it_the_run_ends(field):
    width = field.sim.left[0] + field.sim.right[0]
    put(field, 0, 200.0, field.sim.left[0] + 0.2 * width), put(field, 1, 1000.0, field.sim.left[1] + 0.4 * width)
    reward, terminated, _ = field.step(COAST)
    assert field.sim.off[0] and terminated.tolist() == [False, True, False, False]
    assert reward[1] < reward[0] < reward[2]


def test_being_away_from_the_line_costs_only_with_nobody_near(field):
    put(field, 0, 200.0, field._line[0] - 3.5)
    assert field._for_line()[0] > 0 and field._for_line()[2] == 0
    put(field, 1, 215.0)
    assert field._for_line()[0] == 0


def test_a_faster_section_than_before_is_rewarded(field):
    field.sections.best[:], field.sections.last[:] = 5.0, 5.0
    field.sections._in[:] = 0
    field.sections._since[:2] = field.sim.t[:2] - (4.9, 5.1)
    length = field.sections._length[0] / field.sections._count[0]
    put_s = length + 0.01
    for c in (0, 1):
        field.sim.s[c] = put_s
    won = field._for_time()
    assert won[0] > 0 > won[1] and (won[2:] == 0).all()


def test_a_race_starts_anew_as_one_and_single_cars_join_again_near_the_others():
    env = RacingVecEnv(["Spielberg", "Monza"], 16, CAR, seed=1, episode_steps=80)
    assert env.reset().shape == (16, sight_size(CAR))
    rng, ended = np.random.default_rng(0), np.zeros(16, dtype=int)
    for _ in range(170):
        env.step_async(np.clip(rng.normal([0, 0.2], 0.3, (16, 2)), -1, 1))
        obs, reward, done, infos = env.step_wait()
        assert np.isfinite(obs).all() and np.isfinite(reward).all()
        cut = np.array([info.get("TimeLimit.truncated", False) for info in infos])
        assert all(done[r:r + 4].all() for r in range(0, 16, 4) if cut[r:r + 4].any())
        ended += done
    assert (ended >= 1).all()
    for field in env.fields:
        gaps = np.abs(field._gaps())  # (races, me, other), with a gap of 0 to itself
        assert (np.sort(gaps, axis=2)[:, :, 1] > 5.0).mean() >= 0.8  # not on top of each other


def test_the_same_numbers_in_a_race():
    from f1sim.race.full_race import full_race
    from f1sim.race.sections import Sections
    race = full_race("Spielberg", 4, 3)
    seen = look(race.sim, race._race, ~race.absent, Sections(4, [race.sim.tracks[0].length], 4))
    assert seen.shape == (4, sight_size(CAR)) and seen[1, observation_size(CAR) + 4] == 1.0


def test_cars_join_on_tyres_of_different_age_and_see_the_grip_that_is_left():
    env = RacingVecEnv(["Spielberg"], 32, CAR, seed=3)
    seen, sim = env.reset(), env.fields[0].sim
    wear = sim.condition.state.wear_rear
    assert wear.min() < 0.2 and wear.max() > 0.5
    rear = seen[:, -3]
    assert rear == pytest.approx(5 * (sim.condition.outputs.grip_rear - 1)[env.fields[0].mine], abs=1e-5)
    mine = env.fields[0].mine
    soft = sim.condition.state.compound[mine] == 0
    assert np.corrcoef(wear[mine][soft], rear[soft])[0, 1] < 0


def test_the_teacher_drives_a_field_round_without_leaving_the_road_or_running_into_others():
    env = RacingVecEnv(["Spielberg"], 16, CAR, seed=4, episode_steps=10**6)
    env.reset()
    teacher, ended = env.teacher(), 0
    for _ in range(600):
        env.step_async(teacher())
        ended += env.step_wait()[2].sum()
    field = env.fields[0]
    assert ended <= 4 and field.hits.sum() <= 12


def test_one_car_of_each_race_is_driven_by_the_rules_at_its_own_pace_and_is_not_a_learner():
    env = RacingVecEnv(["Spielberg"], 8, CAR, seed=2)
    assert env.reset().shape[0] == 8 and env.num_envs == 8
    field = env.fields[0]
    assert field.sim.n_cars == 10 and field.mine.tolist() == [0, 1, 2, 3, 5, 6, 7, 8]
    pace = field.rules.pace[[4, 9]]
    assert pace[0] != pace[1] and ((pace >= RIVAL_PACE[0]) & (pace <= RIVAL_PACE[1])).all()
    start = field.sim.travelled[[4, 9]].copy()
    for _ in range(60):
        env.step_async(np.zeros((8, 2), dtype=np.float32))
        env.step_wait()
    assert (field.sim.travelled[[4, 9]] - start > 40).all()  # without being told, behind cars that only roll


def test_some_races_begin_on_the_grid_from_a_standstill_in_a_drawn_order():
    field = RacingEpisodes("Spielberg", 10, np.random.default_rng(3), CAR)
    field._from_grid[:] = [4, -1]
    field._slots[:5] = [3, 1, 0, 2, 4]
    for c in range(10):
        field.spawn(c)
    assert (field.sim.v[:5] == 0).all() and (field.sim.v[5:] > 5).all()
    behind = field._gaps()[0, 2]  # car 2 stands first
    assert behind == pytest.approx([-24, -8, 0, -16, -32], abs=0.5)
    field.sim.v[:5] = 30.0
    field.spawn(0)  # it went off and joins the race again, on the move
    assert field.sim.v[0] > 5


def test_cars_are_put_back_more_often_before_a_place_where_they_went_off():
    field = RacingEpisodes("Spielberg", 10, np.random.default_rng(4), CAR)
    field.crashes[40] = 5.0  # around 2000 m
    places = np.array([field._free_place(0)[0] for _ in range(400)])
    before = (places > 1640) & (places < 1930)
    assert 0.4 < before.mean() < 0.7


def test_wear_costs_what_it_will_lose_later(field):
    field._wear = field._worn()
    field.sim.condition.wear_in(1, 0.5 + field._worn()[1], 0.5 + field._worn()[1])
    more = field._more_wear()
    assert more[1] > 0.4 and more[0] == 0 and (field._more_wear() == 0).all()


def test_the_exam_is_the_same_every_time_and_counts_laps_crashes_passes_and_contacts():
    from f1sim.rl.exam import RaceExam
    exam = RaceExam(["Spielberg"], CAR, cars=4)
    exam._steps = 200
    straight_on = lambda obs: np.tile([0.0, 0.6], (len(obs), 1))
    first, second = exam.measure(straight_on), exam.measure(straight_on)
    assert {k: v for k, v in first.items() if k != "laps"} == {k: v for k, v in second.items() if k != "laps"}
    assert first["laps"][0]["distance_laps"] == pytest.approx(second["laps"][0]["distance_laps"], rel=1e-6)
    assert first["crash_rate"] == 1.0 and not first["laps"][0]["clean"] and first["laps"][0]["distance_laps"] > 0.02
    assert {"passes", "contacts"} <= set(first)


def test_the_rules_pass_the_exam():
    from f1sim.rl.exam import RaceExam
    from f1sim.rl.rules import RuleDriver
    exam = RaceExam(["Spielberg"], CAR, cars=4)
    drive = RuleDriver(exam._alone[0])
    lap = exam.laps(lambda obs: drive())[0]
    assert lap["clean"] and lap["flying_s"] < 1.15 * lap["reference_s"]


def test_a_car_joins_at_about_the_speed_of_the_car_it_is_put_next_to(field):
    field._placed[:] = False
    field._placed[0] = True
    field.sim.place(0, 1000.0, 0.0, 20.0)
    field.spawn(1)
    assert field.sim.v[1] <= 21.0


def test_marbles_do_not_pile_up_for_ever(field):
    field.sky.marbles[:] = 1.0
    field._new_race(np.array([0]))
    assert field.sky.marbles.max() <= 0.4
    field.forget()
    assert field.sky.marbles.max() == 0.0 and field.sky.bare.max() == 0.0


def test_the_quick_expert_drives_like_the_usual_one(field):
    from f1sim.sim.expert import ExpertDriver
    quick = field.rules._expert if field.rules else None
    if quick is None:
        from f1sim.rl.rules import RuleDriver
        quick = RuleDriver(field)._expert
    place = np.array([10.2, 400.9, 800.5, 1200.0])
    for level in (0.0, 0.4, 1.0, 2.7, 99.0):
        quick.level = np.full(4, level)
        for tables in (quick._speeds, quick._accels):
            assert quick._planned(tables, place) == pytest.approx(ExpertDriver._planned(quick, tables, place))


def _focus_pair():
    base = RacingEpisodes("Spielberg", 4, np.random.default_rng(0), CAR, racers=4, rivals=0, race_focus=False)
    focus = RacingEpisodes("Spielberg", 4, np.random.default_rng(0), CAR, racers=4, rivals=0, race_focus=True)
    for f in (base, focus):
        for c in range(4):
            f.spawn(c)
        for c, s in enumerate((200.0, 1000.0, 2400.0, 3400.0)):
            put(f, c, s)
    return base, focus


def test_race_focus_awards_higher_pass_reward_while_default_is_unchanged():
    base, focus = _focus_pair()
    for f in (base, focus):
        put(f, 0, 60.0, 2.5, 45.0)
        put(f, 1, 61.0, -2.5, 30.0)
    for _ in range(HELD_STEPS + 5):
        b_gaps, f_gaps = base._gaps(), focus._gaps()
        base.sim.step(COAST)
        focus.sim.step(COAST)
        b_places, f_places = base._for_places(b_gaps), focus._for_places(f_gaps)
        if b_places.any() or f_places.any():
            break
    assert b_places.tolist() == [0.5, -0.5, 0, 0]
    assert f_places.tolist() == [1.5, -1.5, 0, 0]


def test_race_focus_adds_slipstream_and_battle_bonuses_only_when_clean():
    base, focus = _focus_pair()
    # Car 0 is 20 m behind car 1 at 40 m/s (0.5 s gap -> slipstream bonus +0.008).
    # Car 2 is 3 m beside car 3 (|ds| < 6.0 m -> battle bonus +0.015 each).
    for f in (base, focus):
        put(f, 0, 200.0, -2.0, 40.0)
        put(f, 1, 220.0, -2.0, 40.0)
        put(f, 2, 1000.0, -2.5, 40.0)
        put(f, 3, 1003.0, 2.5, 40.0)
    r_base, _, _ = base.step(COAST)
    r_focus, _, _ = focus.step(COAST)
    assert r_focus[0] - r_base[0] == pytest.approx(0.008, abs=1e-6)
    assert r_focus[1] - r_base[1] == pytest.approx(0.0, abs=1e-6)
    assert r_focus[2] - r_base[2] == pytest.approx(0.015, abs=1e-6)
    assert r_focus[3] - r_base[3] == pytest.approx(0.015, abs=1e-6)


def test_race_focus_skips_bonuses_when_off_track_or_touching():
    base, focus = _focus_pair()
    width = focus.sim.left[0] + focus.sim.right[0]
    for f in (base, focus):
        put(f, 0, 200.0, f.sim.left[0] + 0.2 * width, 40.0)  # off track, drafting car 1
        put(f, 1, 220.0, 0.0, 40.0)
        put(f, 2, 1000.0, 0.0, 50.0)  # runs into car 3
        put(f, 3, 1005.7, 0.0, 42.0)
    r_base, _, _ = base.step(COAST)
    r_focus, _, _ = focus.step(COAST)
    assert focus.sim.off[0] and focus.hits[2] and focus.hits[3]
    assert r_focus[0] - r_base[0] == pytest.approx(0.0, abs=1e-6)
    assert r_focus[2] - r_base[2] == pytest.approx(0.0, abs=1e-6)
    assert r_focus[3] - r_base[3] == pytest.approx(0.0, abs=1e-6)


def test_race_focus_penalises_pedal_jerk_and_uses_tighter_starts():
    base, focus = _focus_pair()
    actions = np.zeros((4, 2))
    actions[0, 1] = 1.0
    r_base, _, _ = base.step(actions)
    r_focus, _, _ = focus.step(actions)
    assert r_focus[0] - r_base[0] == pytest.approx(-0.004, abs=1e-6)
    assert focus.last_pedal[0] == pytest.approx(1.0)
    # Tighten pack starts: compare _free_place distances around car 0 and grid start rates.
    for f in (base, focus):
        f._placed[:] = False
        f._placed[0] = True
        put(f, 0, 1000.0, 0.0, 40.0)
        f.reseed(np.random.default_rng(7))
    b_gaps = np.array([abs(base._free_place(1)[0] - 1000.0) for _ in range(200)])
    f_gaps = np.array([abs(focus._free_place(1)[0] - 1000.0) for _ in range(200)])
    assert 14.0 <= b_gaps.min() and b_gaps.max() <= 45.0
    assert 8.0 <= f_gaps.min() and f_gaps.max() <= 28.0
    b_grid, f_grid = [], []
    for f, out in ((base, b_grid), (focus, f_grid)):
        f.reseed(np.random.default_rng(11))
        for _ in range(400):
            f._new_race(np.array([0]))
            out.append(f._from_grid[0] >= 0)
    assert 0.10 < np.mean(b_grid) < 0.21
    assert 0.24 < np.mean(f_grid) < 0.37


def test_tune_racing_aggressive_preset_and_train_flag():
    from f1sim.rl import train, tune

    preset = tune.EXPERIMENTS["racing_aggressive"]
    assert "--race-focus" in preset and "--upgraded" in preset and "--randomise" in preset
    assert "Silverstone" not in preset and "Suzuka" not in preset
    assert tune.EXPERIMENTS["racing_aggressive"] == [
        "--racing", "--upgraded", "--randomise", "--race-focus", "--car", "f1-2025-calibrated",
        "--tracks", *tune.RACING_MANY_CIRCUITS,
    ]
    assert train.parse(["--racing", "--race-focus"]).race_focus is True
    assert train.parse(["--racing"]).race_focus is False
