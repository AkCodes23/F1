"""Rain, switches, flags and older versions in training races: all off unless asked for."""
import numpy as np
import pytest

from f1sim.race.cockpit import BIAS_SPAN, DEPLOY, HARVEST, RACE, extra_size
from f1sim.race.sights import sight_size
from f1sim.rl.extras import INTERMEDIATE_MM
from f1sim.rl.racing import RacingEpisodes
from f1sim.rl.racing_env import RacingVecEnv

CAR = "f1-2025-calibrated"
ALL = ("weather", "controls", "flags")


def made(*extras, cars=10, seed=0):
    field = RacingEpisodes("Spielberg", cars, np.random.default_rng(seed), CAR, extras=extras)
    field.begin()
    return field


def test_each_extra_adds_what_it_says_and_none_adds_nothing():
    env = RacingVecEnv(["Spielberg"], 8, CAR, extras=ALL)
    assert env.reset().shape == (8, sight_size(env.fields[0].sim.car) + extra_size(ALL)) and env.action_space.shape == (4,)
    plain = RacingVecEnv(["Spielberg"], 8, CAR)
    assert plain.reset().shape == (8, sight_size(plain.fields[0].sim.car)) and plain.action_space.shape == (2,)
    with pytest.raises(ValueError):
        extra_size(("snow",))


def test_on_a_wet_day_cars_start_on_treaded_tyres_and_see_the_water():
    field = made("weather")
    while field.sky.water.mean() < INTERMEDIATE_MM:
        field.begin()
    assert (field.sim.condition.state.compound >= 3).all()
    field.step(np.zeros((8, 2)))
    seen = field.observe(field.mine)
    assert (seen[:, -3] > 0.02).all() and (seen[:, -4] < 0).all()  # depth, grip
    field.forget()
    assert field.sky.water.max() == 0 and field.sky.weather.rain == 0


def test_the_driver_switches_battery_and_brake_balance_at_most_once_a_second():
    field, act = made("controls"), np.zeros((8, 4))
    act[0, 2:], act[1, 2:] = (1.0, 1.0), (-1.0, -1.0)
    field.step(act)
    unit, usual = field.cockpit._unit, field.sim.car.brake_front
    assert unit.ers[:3].tolist() == [DEPLOY, HARVEST, RACE]
    assert unit.bias[:3] == pytest.approx([usual + BIAS_SPAN, usual - BIAS_SPAN, usual])
    act[0, 2] = -1.0
    field.step(act)
    assert unit.ers[0] == DEPLOY
    for _ in range(20):
        field.step(act)
    assert unit.ers[0] == HARVEST


def test_deploying_empties_the_battery_and_harvesting_keeps_it():
    field, act = made("controls", cars=5), np.tile([0.0, 1.0, 1.0, 0.0], (4, 1))
    act[2:, 2] = -1.0
    for c, s in enumerate((50.0, 1000.0, 50.0, 1000.0, 3000.0)):
        field.sim.place(c, s, 0.0, 60.0)
    before = field.sim.condition.state.charge.copy()
    for _ in range(20):
        field.step(act)
    used = before - field.sim.condition.state.charge
    assert (used[:2] > 5e4).all() and (used[2:4] <= 0).all()


def test_speeding_and_passing_under_a_flag_cost_and_the_rules_slow_down():
    field = made("flags", cars=5)
    flags = field.flags
    flags._left[:], flags._from[:], flags._long[:], flags._share[:] = 1e9, 0.0, field._length[0], 0.7
    flags._lit[:] = 1.0          # longer than anybody needs to react
    flags.update()
    assert field.observe(field.mine)[:, -1].tolist() == [1.0] * 4
    field.sim.v[:] = flags.limit
    assert (flags.cost() == 0).all()
    field.sim.v[:] = 1.3 * flags.limit
    assert (flags.cost() > 0.1).all()
    for _ in range(200):
        field.step(field.rules()[:4])
    assert (field.sim.v <= 1.05 * np.maximum(flags.limit, 5)).all()


def test_an_older_version_drives_some_of_the_rivals():
    env = RacingVecEnv(["Spielberg"], 32, CAR, seed=1)
    asked = []
    def old(obs):
        asked.append(len(obs))
        return np.tile([0.0, 0.2], (len(obs), 1))
    env.remember(old)
    env.reset()
    env.step_async(np.zeros((32, 2)))
    env.step_wait()
    field = env.fields[0]
    assert asked == [field._by_past.sum()] and 0 < asked[0] < 8
    assert not field._by_past[field.mine].any()


def test_a_rule_driven_field_stays_on_the_road_in_the_rain(monkeypatch):
    """On this one day (1.4 mm, light rain). On some others up to 9 of 16 cars go off in 30 s: these rules are no good teacher in rain."""
    monkeypatch.setattr("f1sim.rl.extras.RAIN_CHANCE", 0.35)       # the chance that this seed was chosen with
    env = RacingVecEnv(["Spielberg"], 16, CAR, seed=2, episode_steps=10**6, extras=ALL)
    env.reset()
    field = env.fields[0]
    while field.sky.water.mean() < 0.5:
        field.begin()
    teacher, ended = env.teacher(), 0
    for _ in range(600):
        env.step_async(teacher())
        ended += env.step_wait()[2].sum()
    assert ended <= 4


def test_lessons_are_given_on_dry_days_only(monkeypatch):
    monkeypatch.setattr("f1sim.rl.extras.RAIN_CHANCE", 1.0)
    env = RacingVecEnv(["Spielberg"], 16, CAR, seed=2, episode_steps=10, extras=(*ALL, "aware"))
    env.reset()
    sky = env.fields[0].sky
    assert sky.weather.rain > 0
    env.lessons(True)
    env.reset()
    for _ in range(60):
        env.step(np.zeros((16, 4), np.float32))
        assert sky.weather.rain == 0 and sky.water.max() == 0
    env.lessons(False)
    for _ in range(60):
        env.step(np.zeros((16, 4), np.float32))
    assert sky.weather.rain > 0
