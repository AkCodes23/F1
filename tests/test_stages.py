"""What counts as a pass in training, and how races and their rewards come in step by step."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from f1sim.race.sights import OTHERS
from f1sim.rl.passing import HELD_STEPS, Passes
from f1sim.rl.racing import RacingEpisodes
from f1sim.rl.racing_env import RacingVecEnv
from f1sim.rl.stages import SOLO_LEFT, racing_rewards, solo_share
from f1sim.sim.batch import observation_size

CAR = "f1-2025-calibrated"
YES, NO = np.ones((1, 2), bool), np.zeros((1, 2), bool)


def gaps(ahead: float) -> np.ndarray:
    """Of two cars, when the second one is so many metres ahead of the first."""
    return np.array([[[0.0, ahead], [-ahead, 0.0]]])


def drive(passes, steps, off=NO, ahead=-3.0):
    total = np.zeros((1, 2), int)
    for _ in range(steps):
        total += passes.update(gaps(ahead), gaps(ahead), off, YES)
    return total.tolist()


def test_a_pass_counts_only_once_it_was_held():
    passes = Passes(1, 2)
    assert not passes.update(gaps(1.0), gaps(-1.0), NO, YES).any()
    assert drive(passes, HELD_STEPS - 1) == [[0, 0]]
    assert drive(passes, 5) == [[1, -1]]


def test_a_place_that_is_taken_back_at_once_counts_for_nobody():
    passes = Passes(1, 2)
    passes.update(gaps(1.0), gaps(-1.0), NO, YES)
    drive(passes, 10)
    passes.update(gaps(-1.0), gaps(1.0), NO, YES)
    assert drive(passes, 2 * HELD_STEPS, ahead=3.0) == [[0, 0]]


@pytest.mark.parametrize("who", [0, 1])
def test_who_leaves_the_road_or_ends_the_run_before_that_settles_nothing(who):
    for ends in (True, False):
        passes, off = Passes(1, 2), NO.copy()
        off[0, who] = not ends
        passes.update(gaps(1.0), gaps(-1.0), NO, YES)
        if ends:
            passes.forget(np.array([who]))
        else:
            passes.update(gaps(-1.0), gaps(-1.0), off, YES)
        assert drive(passes, 2 * HELD_STEPS) == [[0, 0]]


def test_cars_alone_neither_see_nor_meet_the_others_and_may_use_the_flap():
    f = RacingEpisodes("Spielberg", 5, np.random.default_rng(0), CAR)
    f.solo_share = 1.0
    f.begin()
    for c in range(2):
        f.sim.place(c, 300.0 + c, 0.0, 50.0)
    f.step(np.zeros((4, 2)))
    own = observation_size(CAR)
    assert (f.observe()[:, own:own + OTHERS] == 0).all() and not f.hits.any() and not f.passes.any()
    f._surround(f._gaps())
    assert f.sim.drs_allowed.all()


def test_races_and_their_rewards_come_in_step_by_step():
    at = np.linspace(0, 1, 21)
    solo, share = [solo_share(p) for p in at], [racing_rewards(p) for p in at]
    assert solo[0] == 1.0 and solo[-1] == SOLO_LEFT > 0 and (np.diff(solo) <= 0).all()
    assert share[0] == 0.0 and share[-1] == 1.0 and (np.diff(share) >= 0).all()


def test_an_environment_grows_and_is_a_full_race_if_nobody_says_otherwise():
    env = RacingVecEnv(["Spielberg"], 8, CAR)
    env.reset()
    assert env.fields[0].present.all() and env.fields[0].rewards_share == 1.0
    env.grow(0.0)
    env.reset()
    assert not env.fields[0].present.any() and env.fields[0].rewards_share == 0.0


def test_the_rules_are_asked_once_for_lessons_and_rivals_together():
    with_lessons, without = (RacingVecEnv(["Spielberg"], 8, CAR, seed=2) for _ in range(2))
    seen = [env.reset() for env in (with_lessons, without)]
    rules, asked = with_lessons.fields[0].rules, []
    work = rules.drive
    rules.drive = lambda: (asked.append(1), work())[1]
    teacher, rng = with_lessons.teacher(), np.random.default_rng(0)
    for step in range(60):
        teacher()
        actions = rng.uniform(-0.5, 0.5, (8, 2)).astype(np.float32)
        seen = [env.step(actions)[0] for env in (with_lessons, without)]
        assert np.array_equal(*seen) and len(asked) == step + 1


def test_ppo_learns_as_often_with_more_cars():
    from f1sim.rl.algorithms import build
    few, many = (build("ppo", RacingVecEnv(["Spielberg"], n, CAR), 0, float, "cpu") for n in (480, 960))
    assert few.n_steps == 512 and many.n_steps * many.n_envs == few.n_steps * few.n_envs


def test_the_number_of_cars_can_be_tried_out_but_not_in_a_stage():
    from f1sim.rl.train import parse
    assert parse(["--cars", "512"]).cars == 512 and parse([]).cars is None
    with pytest.raises(SystemExit):
        parse(["--cars", "512", "--stage", "final"])
