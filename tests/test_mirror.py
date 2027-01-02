import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.race.cockpit import SEEN
from f1sim.rl.mirror import Mirror, landmarks
from f1sim.rl.racing import RacingEpisodes
from f1sim.rl.split import SplitRacingVecEnv
from f1sim.sim.damage import Damage
from f1sim.sim.dynamics import FORCE

CAR, ALL = "f1-2025-calibrated", tuple(SEEN)


def turned_over(field) -> None:
    """The same moment in a world in which y points the other way: road, cars, wind, damage and what others remember of them."""
    s, aware = field.sim, field.aware
    s._cy *= -1
    ex, ey = s._ex.copy(), s._ey.copy()
    s._ex[:], s._ey[:] = ex[:, ::-1], -ey[:, ::-1]
    for table in (s._theta, s._turn, s._bank, s._curvature, s.y, s.heading, s.vy, s.yaw_rate, s.steer, s.lateral, field.sky.crosswind):
        table *= -1
    s.left, s.right = s.right.copy(), s.left.copy()
    for name in ("slip_front", "slip_rear", "ay"):
        s.force[:, FORCE[name]] *= -1
    aware._kerb, aware.reaction._past[:, [1, 3]] = aware._kerb[:, ::-1].copy(), -aware.reaction._past[:, [1, 3]]
    damage = next(e for e in s.effects if isinstance(e, Damage))
    damage.nose_side *= -1
    damage.floor_side *= -1


def test_a_driver_in_the_mirror_sees_the_world_turned_over():
    field, rng = RacingEpisodes("Spielberg", 20, np.random.default_rng(3), CAR, 10**9, extras=ALL, mix="race", randomise=True), np.random.default_rng(1)
    field.begin()
    for _ in range(40):
        actions = field.by_rules(field.mine)
        actions[:, 0] += rng.normal(0, 0.25, len(actions))
        _, terminated, truncated = field.step(actions)
        for c in np.flatnonzero(terminated | truncated):
            field.spawn(c)
    before, turn = field.observe().copy(), Mirror(CARS[CAR], ALL)
    turned_over(field)
    assert before.shape[1] == turn.size
    np.testing.assert_allclose(field.observe(), turn.seen(before), atol=1e-5)
    np.testing.assert_array_equal(turn.seen(turn.seen(before)), before)


@pytest.mark.parametrize("extras", [(), ("flags",), ALL])
def test_only_what_the_learner_is_told_changes(extras):
    plain, mirrored = (SplitRacingVecEnv(["Spielberg", "Monza"], 16, CAR, seed=4, processes=2, extras=extras, episode_steps=40, mirror=m) for m in (False, True))
    turn, rng = Mirror(CARS[CAR], extras), np.random.default_rng(2)
    try:
        def same(a, b):
            np.testing.assert_array_equal(a[::2], b[::2])
            np.testing.assert_array_equal(turn.seen(a[1::2]), b[1::2])
        same(plain.reset(), mirrored.reset())
        ended = 0
        for _ in range(45):
            actions = rng.uniform(-1, 1, (16, plain.action_space.shape[0]))
            others = actions.copy()
            others[1::2] = turn.done(actions[1::2])
            (obs, reward, done, infos), (obs2, reward2, done2, infos2) = plain.step(actions), mirrored.step(others)
            same(obs, obs2)
            np.testing.assert_array_equal(reward, reward2)
            np.testing.assert_array_equal(done, done2)
            for i in np.flatnonzero(done):
                last = infos[i]["terminal_observation"]
                np.testing.assert_array_equal(turn.seen(last) if i % 2 else last, infos2[i]["terminal_observation"])
            ended += done.sum()
        assert ended
    finally:
        plain.close(), mirrored.close()


def test_half_of_the_cars_do_not_see_the_landmarks():
    plain, blind = (SplitRacingVecEnv(["Spielberg"], 8, CAR, seed=4, processes=1, extras=ALL, episode_steps=12, mirror=True, blind=b) for b in (False, True))
    places = landmarks(ALL)
    assert len(places) == 11
    def same(a, b):
        np.testing.assert_array_equal(a[[0, 1, 4, 5]], b[[0, 1, 4, 5]])
        assert np.abs(a[:, places]).max() > 0 and not b[[2, 3, 6, 7]][:, places].any()
        np.testing.assert_array_equal(np.delete(a, places, 1), np.delete(b, places, 1))
    try:
        same(plain.reset(), blind.reset())
        for _ in range(14):
            actions = np.zeros((8, 4))
            (obs, _, done, infos), (obs2, _, _, infos2) = plain.step(actions), blind.step(actions)
            same(obs, obs2)
            for i in np.flatnonzero(done):
                assert infos2[i]["terminal_observation"][places].any() == (i % 4 < 2)
    finally:
        plain.close(), blind.close()


def test_a_higher_price_of_a_crash_changes_nothing_else():
    usual, dear = (SplitRacingVecEnv(["Spielberg", "Monza"], 16, CAR, seed=4, processes=2, extras=ALL, mix="race", crash_price=price) for price in (1.0, 4.0))
    try:
        np.testing.assert_array_equal(usual.reset(), dear.reset())
        crashes, actions = 0, np.tile([0.3, 1.0, 0.0, 0.0], (16, 1))
        for _ in range(80):
            (obs, reward, done, _), (obs2, reward2, _, _) = usual.step(actions), dear.step(actions)
            np.testing.assert_array_equal(obs, obs2)
            more = reward - reward2
            assert not more[~done].any()
            crashes += (more > 5.0).sum()
        assert crashes
        usual.grow(0.0, 4.0), dear.grow(0.0)        # the price can rise during a run
        for _ in range(80):
            (_, reward, _, _), (_, reward2, _, _) = usual.step(actions), dear.step(actions)
            np.testing.assert_array_equal(reward, reward2)
    finally:
        usual.close(), dear.close()


def test_a_place_can_be_worth_more():
    from f1sim.rl.racing import PASS_REWARD, RacingEpisodes
    for worth in (1.0, 3.0):
        field = RacingEpisodes("Monza", 5, np.random.default_rng(0), CAR, extras=ALL, mix="race", pass_worth=worth)
        due = np.zeros((1, field.racers, field.racers), dtype=bool)
        due[0, 0, 1] = True
        field._passes.settle = lambda *_: due
        field.aware.told.aggression[:] = 0
        field._worth = lambda: (1.0, 1.0)
        won = field._for_places(field._gaps())
        assert won[0] == -won[1] == PASS_REWARD * worth and not won[2:].any()


def test_catching_and_passing_pays_on_the_way():
    from f1sim.rl.racing import PASS_REWARD, RacingEpisodes
    field = RacingEpisodes("Monza", 5, np.random.default_rng(0), CAR, extras=ALL, mix="race", chase_worth=1.0)
    field.present[:], field.sim.off[:] = True, False
    field._blamed = np.zeros((1, 5, 5))
    field.flags.no_passing[:] = False
    field._worth = lambda: (np.ones((1, 5, 5)), np.ones((1, 5, 5)))
    nobody, first = np.zeros(5, dtype=bool), np.arange(5) == 0

    def gaps(mine: float) -> np.ndarray:        # of car 0 to car 1, and the others far away from both and from each other
        at = np.array([0.0, mine, 1000.0, 2000.0, 3000.0])
        return (at[None, :] - at[:, None])[None]

    way = [field._for_chase(gaps(a), gaps(b), nobody) for a, b in ((150.0, 20.0), (20.0, 60.0), (60.0, 5.0), (5.0, -150.0))]
    whole = field._for_chase(gaps(150.0), gaps(-150.0), nobody)
    np.testing.assert_allclose(sum(way), whole)                             # by every way the same
    assert way[0][0] > 0 > way[1][0] and 0.95 * PASS_REWARD < whole[0] == -whole[1] < PASS_REWARD and not whole[2:].any()
    assert field._for_chase(gaps(5.0), gaps(-150.0), first)[0] < -0.95 * PASS_REWARD          # going off after a dive gives the place back
    field._blamed[0, 0, 1] = 1.0
    assert not field._for_chase(gaps(20.0), gaps(5.0), nobody).any()        # a push brings nothing and costs the other nothing
