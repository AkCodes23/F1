"""Situations that training races begin with (rl/moments.py), and what is paid in them."""
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from f1sim.car.race_car import CORRECTED
from f1sim.rl import course, moments, tales, train
from f1sim.rl.drills import DrillExam
from f1sim.rl.extras import WRECK_M, WRECK_SHARE
from f1sim.rl.racing import CARE, RACERS, RacingEpisodes, RacingFields, wrapped
from f1sim.rl.racing_env import RacingVecEnv

ALL = ("weather", "controls", "flags", "aware")


def field(mix="day", cars=10, seed=0, **options):
    return RacingEpisodes("Spielberg", cars, np.random.default_rng(seed), CORRECTED, extras=ALL, mix=mix, **options)


def begin(f, name):
    """All races with this situation."""
    kind = moments.FIRST + moments.NAMES.index(name)
    f.mix.draw = lambda rng, alone: kind
    f._day = 0
    f.begin()
    return f


@pytest.mark.parametrize("mix", moments.MIXES)
def test_every_situation_gets_its_share_of_the_driving_time(mix):
    drawer, rng = moments.Mix(mix, None), np.random.default_rng(0)
    time = Counter()
    for _ in range(30_000):
        kind = drawer.draw(rng, 0.0)
        time["alone" if kind is None else moments.NAMES[kind - moments.FIRST]] += moments.ALONE_S if kind is None else moments.MOMENTS[kind - moments.FIRST].seconds
    total = sum(time.values())
    assert sum(drawer.shares.values()) == pytest.approx({"race": 0.5, "day": 0.75, "craft": 0.4 + 1 / 3}[mix])
    for name, share in drawer.shares.items():
        assert time[name] / total == pytest.approx(share, abs=0.012), name
    assert drawer.draw(rng, 1.0) is None


@pytest.mark.parametrize("name", moments.NAMES)
def test_races_can_begin_with_it_and_go_on(name):
    f = begin(field("craft", cars=20), name)
    moment = moments.MOMENTS[moments.NAMES.index(name)]
    assert f.present.any() != moment.alone and f.present.all() != moment.alone and np.isfinite(f.observe()).all()
    assert (f._lasts == round(f.episode_steps * moment.seconds / 60)).all()
    if not moment.alone:
        assert not f._touch(f.sim.lateral.copy())[0].any()            # nobody starts inside another car
    gone = 0
    for _ in range(60):
        actions = np.zeros((len(f.mine), 4))
        actions[:, :2] = f.rules.show()[f.mine]
        reward, terminated, truncated = f.step(actions)
        assert np.isfinite(reward).all()
        gone += terminated[f.mine].sum()
        for c in np.flatnonzero(terminated | truncated):
            f.spawn(c)
    assert gone <= 4 and np.isfinite(f.observe()).all()


def test_side_by_side_is_level_and_an_attack_is_close():
    f = begin(field("race", cars=20), "side by side")
    gaps = f._gaps()
    assert (np.abs(gaps[:, 0, 1]) < 7).all() and (np.abs(gaps[:, 2, 3]) < 7).all()
    assert (np.abs(np.diff(f.sim.lateral.reshape(-1, RACERS)[:, :2])) > 2.3).all()
    f = begin(f, "attack")
    assert (np.abs(f._gaps()[:, 0, 4]) < 110).all() and (np.abs(f._gaps()[:, 1, 2]) < 110).all()
    behind = f._gaps()[:, 0, 4] < 0                      # the rival is the one that attacks
    assert (f.rules.attacker.on == behind).all() or f._by_past.any()


def test_a_stopped_car_stays_and_is_no_place_to_win():
    f = begin(field("day"), "stopped car")
    wrecks = f._rivals
    there = f.sim.s[wrecks].copy()
    assert f.sim.held[wrecks].all() and not f.sim.held[f.mine].any()
    f.aware.told.penalty[:], f.aware.told.let_by[:] = 0.0, 0.0
    won, _ = f._worth()
    assert (won[:, :4, 4] == 0).all() and (won[:, :4, :4] == 1).all()
    for _ in range(100):
        ended = np.logical_or(*f.step(np.zeros((8, 4)))[1:])
        assert not ended[wrecks].any() or f.hits[wrecks].any()
    assert np.abs(wrapped(f.sim.s[wrecks] - there, f._length[0])).max() < 5
    for c in range(10):
        f.spawn(c)
    assert not f.sim.held.any()


def test_a_blue_flag_is_shown_costs_who_ignores_it_and_makes_the_place_free():
    f = begin(field("day", cars=5), "lapping")
    lapper, lapped = 0, 1
    assert f._lapped_by.tolist() == [-1, 0, -1, 2, -1]
    f.sim.v[:] = 50.0
    f.sim.s[lapper] = f.sim.s[lapped] - 20.0
    f.aware.told.penalty[:] = 0.0
    won, given = f._worth()
    assert won[0, lapper, lapped] == 1 and given[0, lapper, lapped] == 0 and won[0, lapped, lapper] == 0
    costs = [f._for_yielding()[lapped] for _ in range(100)]
    assert f.aware.told.blue[lapped] == 1 and costs[0] == 0 and costs[-1] == moments.HELD_UP_COST
    assert sum(cost == 0 for cost in costs) == pytest.approx(moments.BLUE_FREE_S / f.sim.dt, abs=2)
    f.sim.s[lapper] = f.sim.s[lapped] + 20.0
    assert f._for_yielding()[lapped] == 0 and f._lapped_by[lapped] == -1 and f.aware.told.blue[lapped] == 0


def test_a_slow_zone_lies_just_ahead():
    f = begin(field("day"), "slow zone")
    first = [np.flatnonzero(f.race == r)[np.argmax((f._gaps()[r] <= 0).all(axis=1))] for r in range(2)]
    ahead = (f.flags._from - f.sim.s[first]) % f._length[0]
    assert ((ahead >= 149) & (ahead <= 301)).all() and (f.flags._left > 0).all()


def test_orders_and_care_change_the_price_of_wear():
    f = begin(field("craft"), "push or save")
    told = f.aware.told.push
    assert set(told) <= {-1.0, 1.0} and not f.present.any()
    care = CARE ** f.aware.told.style[:, 3]
    assert np.allclose(f._wear_price, care * np.where(told < 0, moments.WEAR_PRICE, 1 / moments.WEAR_PRICE))


def test_a_place_against_a_car_that_still_has_to_stop_is_worth_little():
    f = begin(field("craft", cars=20), "when to fight")
    f.aware.told.penalty[:] = 0.0
    won, given = f._worth()
    assert (won[:, 0, 4] == moments.FREE_PLACE).all() and (given[:, 4, 0] == moments.FREE_PLACE).all() and (won[:, 1, 2] == moments.FREE_PLACE).all()


def test_a_flying_lap_has_little_fuel_and_new_soft_tyres():
    f = begin(field("craft"), "flying lap")
    state = f.sim.condition.state
    assert (state.fuel <= 10).all() and (state.compound == 0).all() and (state.wear_front < 0.3).all()


def test_the_learners_drive_through_every_situation_of_a_mix():
    env = RacingVecEnv(["Spielberg", "Monza"], 40, CORRECTED, seed=1, episode_steps=60, extras=ALL, randomise=True, mix="day")
    env.grow(1.0)
    env.reset()
    for _ in range(400):
        obs, reward, *_ = env.step(np.zeros((40, 4), np.float32))
        assert np.isfinite(obs).all() and np.isfinite(reward).all()
    kinds = env.starts()
    assert all(kinds[name]["ended"] for name in moments.MIXES["day"]) and kinds["ordinary"]["ended"]
    assert set(kinds) == {*tales.NAMES, *moments.NAMES}


def test_a_mix_needs_what_its_situations_are_told_with():
    with pytest.raises(ValueError):
        RacingEpisodes("Spielberg", 10, np.random.default_rng(0), CORRECTED, mix="race")
    with pytest.raises(ValueError):
        moments.Mix("rain", None)


@pytest.mark.parametrize("track", ["Spielberg", "Monza"])
def test_no_start_is_a_crash_that_nobody_could_avoid(track):
    """Half a second is too short for a mistake of the driver."""
    f = RacingEpisodes(track, 50, np.random.default_rng(4), CORRECTED, extras=ALL, mix="craft")
    for name in moments.NAMES:
        begin(f, name)
        assert (f.sim.v <= [0.95 * f.sim.safe_speed(c, f.sim.s[c]) + 1.0 for c in range(50)]).all(), name
        for _ in range(10):
            actions = np.zeros((40, 4))
            actions[:, :2] = f.rules.show()[f.mine]
            ended = f.step(actions)[1]
            assert not ended[f.mine].any(), (name, np.flatnonzero(ended))


def test_the_rule_driver_keeps_to_a_slow_zone():
    """It teaches the others, and it used to run up to a third above a limit that fell quickly."""
    found = DrillExam(["Monza"], extras=ALL, starts=40, drills=("slow zone",)).measure()["slow zone"]
    assert found["done"] > 0.7


def test_on_some_circuits_all_sixteen_cars_start_a_race():
    fields = RacingFields(["Spielberg", "Monza"], 64, seed=0, extras=ALL, mix="race", full_grids=("Monza",))
    fields.grow(0.0)
    fields.reset()
    few, full = fields.fields
    assert (few.racers, few.sim.n_cars, full.racers, full.sim.n_cars) == (5, 40, 16, 32)
    assert len(full.mine) == 32 and full.present.all() and (full.sim.v == 0).all()
    assert sorted(full._slots[:16]) == list(range(16)) and len(np.unique(full.sim.s[:16])) == 16
    drive = fields.teacher()
    for _ in range(200):
        obs, reward, _, _ = fields.step(drive())
    assert np.isfinite(obs).all() and np.isfinite(reward).all() and np.median(full.sim.v) > 20
    assert "cold grid" in fields.starts()


def test_full_grids_need_a_number_of_cars_that_fills_them():
    with pytest.raises(ValueError, match="multiple of 16"):
        RacingFields(["Monza"], 40, extras=ALL, full_grids=("Monza",))


def test_the_course_has_cars_for_full_grids():
    for algo in course.ALGOS:
        args = train.parse(["--algo", algo, "--name", "x", *course.SAME, *course.STAGES[1].own])
        assert train._filling(train.ALGORITHMS[algo][0], args) % (16 * 12) == 0


def test_a_stopped_car_gets_a_double_yellow_and_may_be_passed_under_it():
    f = begin(field("day", cars=20), "stopped car")
    wrecks, delay = f.sim.s[f._rivals], f.flags._due.copy()
    assert (delay >= 0).all() and delay.max() <= moments.MARSHALS_S[1]
    for _ in range(int(delay.max() / f.sim.dt) + 2):
        f.flags.update()
    assert np.allclose((wrecks - f.flags._from) % f._length[0], WRECK_M[0], atol=0.1) and (f.flags._share == WRECK_SHARE).all() and (f.flags._left > 15).all()
    me, wreck = 0, f._rivals[0]
    f.sim.s[me] = f.sim.s[wreck] - 1.0
    before = f._gaps()
    f.sim.s[me] = f.sim.s[wreck] + 1.0
    f.flags.update()
    assert f.flags.no_passing[me] and f._for_places(before)[me] == 0
    f.flags.lift(0)
    assert f.flags._left[0] == 0


def test_rivals_make_mistakes_in_training_and_none_in_an_exam():
    f = begin(field("race", cars=40), "traffic")
    f.mistakes.made[:] = 0
    for k in range(600):
        for c in np.flatnonzero(np.logical_or(*f.step(f.by_rules(f.mine))[1:])):
            f.spawn(c)
        if k == 300:
            assert f.mistakes.made.sum() > 0
            made, f.attacks = f.mistakes.made.sum(), False
    assert f.mistakes.made.sum() == made


def test_rivals_come_from_several_older_versions():
    f = field("race", cars=40)
    env = type("Env", (), {"fields": [f]})()
    from f1sim.rl.racing import MOST_PAST, RacingFields
    versions = [lambda obs, k=k: np.tile([0.0, k / 10, 0.0, 0.0], (len(obs), 1)) for k in range(6)]
    for version in versions:
        RacingFields.remember(env, version)
    assert f.past == [versions[0], *versions[-(MOST_PAST - 1):]]
    f.begin()
    assert 0 < f._by_past.sum() < 8 and len(set(f._version[f._by_past])) > 1 and not f._by_past[f.mine].any()
    assert np.isfinite(f.step(f.by_rules(f.mine))[0]).all()
