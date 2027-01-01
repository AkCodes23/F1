"""What a driver knows of its tyres, the road ahead, DRS, its rivals and the race, and how runs with it begin."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED
from f1sim.race.awareness import CORNER_S, GROUPS, SIZE, STRAIGHT_MPS, Awareness
from f1sim.race.neighbours import nearest_cars
from f1sim.rl import tales
from f1sim.rl.racing import RacingEpisodes
from f1sim.rl.racing_env import RacingVecEnv
from f1sim.rl.racing_sim import race_sim
from f1sim.sim.dynamics import COND, FORCE

ALL = ("weather", "controls", "flags", "aware")
FROM = dict(zip((name for name, _ in GROUPS), np.cumsum([0] + [n for _, n in GROUPS])))
WIDE = dict(GROUPS)


@pytest.fixture(scope="module")
def sim():
    return race_sim("Spielberg", 4, CORRECTED, 0)


@pytest.fixture
def aware(sim):
    for c in range(4):
        sim.fit(c, compound="medium")
        sim.place(c, 1000.0 * c, 0.0, 30.0)
    made = Awareness(sim)
    made.meet(np.zeros(4, dtype=int), np.ones(4, dtype=bool))
    return made


def group(seen, name):
    return seen[:, FROM[name]:FROM[name] + WIDE[name]]


def field(solo=0.0, cars=20, seed=0, **options):
    made = RacingEpisodes("Spielberg", cars, np.random.default_rng(seed), CORRECTED, extras=ALL, **options)
    made.solo_share = solo
    made.begin()
    return made


def test_there_are_eighty_three_numbers_all_within_reach(aware):
    seen = aware.look()
    assert SIZE == 83 and seen.shape == (4, SIZE) and np.isfinite(seen).all() and np.abs(seen).max() <= 1.5


def test_the_driver_sees_which_tyres_it_has_and_how_far_they_are_from_their_best(sim, aware):
    state = sim.condition.state
    sim.fit(1, compound="hard", tyre_temp=40.0)
    sim.place(1, 0.0)
    state.tyre_laps[1], state.wear_rear[1] = 10, 0.5
    tyres = group(aware.look(), "own tyres")[1]
    assert tyres[:5].tolist() == [0, 0, 1, 0, 0] and tyres[6] == 0.5 and tyres[11] == 0.5
    assert (tyres[7:11] < -1).all() and tyres[8] < 0     # C below the best


def test_the_braking_point_comes_nearer_and_the_speed_to_reach_there_is_that_of_the_corner(sim, aware):
    corners = aware.corners
    k = int(np.argmin(corners.speed))       # the slowest corner
    for c, before in enumerate((200.0, 100.0, 5.0)):
        sim.place(c, corners.start[k] - before, 0.0, 70.0)
    seen = group(aware.look(), "braking point")
    assert (np.diff(seen[:3, 0]) > 0).all() and seen[2, 0] > 0.95
    assert seen[:3, 1] == pytest.approx((70.0 - corners.speed[k]) / 50.0, abs=0.01)


def test_corners_follow_each_other_around_the_lap_and_each_takes_speed_off(aware):
    corners = aware.corners
    assert len(corners.start) >= 5 and corners.speed.min() < 30 < corners.speed.max()
    long = (corners.end - corners.start) % corners.length
    gap = (np.roll(corners.start, -1) - corners.start) % corners.length
    assert (0 < long).all() and (long <= gap + 1e-6).all() and gap.sum() == pytest.approx(corners.length)


def test_the_cars_around_are_those_of_the_other_numbers(sim, aware):
    for c, s in enumerate((500.0, 530.0, 470.0, 560.0)):
        sim.place(c, s, 0.0, 50.0)
    sim.heading[1] += 0.2
    race, there = np.zeros(4, dtype=int), np.ones(4, dtype=bool)
    others = aware.nearest()
    table = nearest_cars(sim.x, sim.y, sim.heading, sim.v, sim.vy, sim.s, race, there, np.full(4, sim.tracks[0].length), 2, 120.0)
    assert others[0].tolist() == [1, 3, 2, -1] and ((others >= 0) == (table[:, :, 4] > 0)).all()
    around = group(aware.look(), "cars around")[0]
    assert around[0] > 0.3 and around[3] == 0 and around[7] == 0 and around[4] == pytest.approx(0.67)


def test_a_car_alone_has_nothing_in_the_numbers_of_rivals(sim, aware):
    aware.meet(np.zeros(4, dtype=int), np.zeros(4, dtype=bool))
    aware.corners.seconds[:], aware.told.must_stop[:] = np.arange(4)[:, None], 1.0
    seen = aware.look()
    for name in ("cars around", "corners", "last straight", "must stop"):
        assert not group(seen, name).any()
    assert not group(seen, "race")[:, 2:].any()


def test_corner_times_say_where_a_rival_is_weak(sim, aware):
    corners, at = aware.corners, 500.0
    for c, s in enumerate((at, at + 30.0, at - 30.0, 3000.0)):
        sim.place(c, s, 0.0, 50.0)
    coming = corners.next[corners.at(np.array([at]))][0]
    corners.seconds[:], corners.top[:] = 5.0, 80.0
    corners.seconds[1, coming[1]] += CORNER_S            # the car ahead loses time in the second corner from here
    corners.top[2] -= STRAIGHT_MPS                       # the car behind is slow on the straights
    seen = aware.look()
    assert group(seen, "corners")[0].tolist() == pytest.approx([0, 1, 0, 0, 0, 0])
    assert group(seen, "last straight")[0].tolist() == pytest.approx([0, 1])


def test_corners_are_timed_as_they_are_driven(sim):
    made, v = Awareness(sim).corners, 40.0
    s, now, done = np.full(4, made.start[0] - 100.0) % made.length, 0.0, []
    for _ in range(400):
        now, s = now + 0.05, (s + v * 0.05) % made.length
        done += [found for found in made.update(now, s, np.full(4, v)) if found[0] == 0]
    first = done[0]
    assert first[1] == 0 and first[2] == pytest.approx(((made.end[0] - made.start[0]) % made.length) / v, abs=0.02) and first[3] == v
    assert made.seconds[0, 0] == pytest.approx(first[2])
    made.restart(0)
    assert np.isnan(made.seconds[0]).all()


def test_each_kind_of_start_is_what_it_says_and_long_runs_do_not_crowd_out_the_others():
    rng = np.random.default_rng(1)
    drawn = np.array([tales.draw_kind(rng) for _ in range(20_000)])
    time = np.bincount(drawn, minlength=len(tales.ALONE)) * [kind.seconds for kind in tales.ALONE]
    assert time / time.sum() == pytest.approx([kind.share for kind in tales.ALONE], abs=0.02)
    f = field(1.0)
    state = f.sim.condition.state
    for kind, warm in ((tales.COLD, (state.core_front < 76)), (tales.HOT, state.core_front > 109)):
        f.kind[:] = kind
        for c in range(20):
            f.spawn(c)
        low, high = tales.COLD_C if kind == tales.COLD else tales.HOT_C
        assert ((state.core_front >= low) & (state.core_front <= high)).all()
    f.kind[:] = tales.WORN_OUT
    for c in range(20):
        f.spawn(c)
    assert state.wear_front.mean() > 0.6 and (state.tyre_laps >= 10).all() and (state.aged_front > 0).all()


def test_runs_on_cold_tyres_last_longer():
    f = field(1.0, episode_steps=40)
    f.clock[:], f._lasts[:], f.kind[:] = 0, [40, 100, 40, 100], [0, 1, 0, 1]
    f._day = 0
    ended = np.zeros(4, dtype=int)
    for step in range(1, 100):
        truncated = f.step(np.zeros((len(f.mine), 4)))[2].reshape(4, -1)[:, 0]
        ended = np.where((ended == 0) & truncated, step, ended)
        for c in np.flatnonzero(f.stalled >= 60):
            f.spawn(c)
    assert ended[0] == 40 and ended[2] == 40 and ended[1] in (0, 100)


def test_drs_opens_only_in_a_zone_after_a_second_at_its_line():
    f = field(0.0, cars=5)
    line, (start, _) = f.aware.detection[2], f.aware.zones[2]
    f._lines.reset(np.arange(5))
    for c, back in enumerate((20.0, 50.0, 400.0, 800.0, 1200.0)):
        f.sim.place(c, line - back, 0.0, 45.0)
    f.present[:] = True
    opened, eligible = np.zeros(5, dtype=bool), np.zeros(5, dtype=bool)
    for _ in range(300):
        act = np.zeros((4, 4))
        act[:, :2] = f.expert().show()[:4]
        f.step(act)
        assert not (f.sim.drs_allowed & ((f.sim.s - start) % f._length > 700)).any()
        opened, eligible = opened | f.sim.drs_allowed, eligible | f.aware.eligible[:, 2]
    assert not eligible[0] and eligible[1] and opened[1] and not opened[0]


def test_a_race_starts_with_what_was_measured_of_each_kind_of_driver():
    f = field(0.0)
    f.memory.seconds[tales.LEARNER], f.memory.seconds[tales.RULES] = 4.0, 4.0
    f.memory.top[:] = 80.0
    for c in range(20):
        f.spawn(c)
    seconds = f.aware.corners.seconds
    assert seconds[f.mine].mean() == pytest.approx(4.0, abs=0.05)
    slow = f.rules.pace[f._rivals]
    assert seconds[f._rivals].mean(axis=1) == pytest.approx(4.0 / np.sqrt(slow), rel=0.02)


def test_a_title_at_stake_makes_a_crash_dearer_only_once_racing_counts():
    f = field(0.0, cars=5)
    rewards = []
    for share, stake in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
        f.rewards_share, f.aware.told.stake[:] = share, stake
        f.reseed(np.random.default_rng(3))
        f.stalled[:] = 10**6
        f.sim.v[:] = 0.0
        rewards.append(f.step(np.zeros((4, 4)))[0][0])
    assert rewards[0] - rewards[1] == pytest.approx(3.0, abs=0.3) and rewards[2] == pytest.approx(-2.0, abs=0.3)


def test_the_exam_does_not_depend_on_what_was_trained_before():
    seen = []
    for warm in (0, 60):
        f = field(1.0, cars=10)
        for _ in range(warm):
            f.step(np.zeros((8, 4)))
        f.solo_share = 0.0
        f.reseed(np.random.default_rng(5))
        f.forget()
        f.begin()
        seen.append(f.observe(f.mine))
    assert np.array_equal(*seen)


def test_drivers_learn_in_it():
    env = RacingVecEnv(["Spielberg", "Monza"], 16, CORRECTED, seed=1, episode_steps=80, extras=ALL, randomise=True)
    env.grow(0.0)
    obs = env.reset()
    for _ in range(120):
        obs, reward, _, _ = env.step(np.random.default_rng(0).uniform(-1, 1, (16, 4)))
        assert np.isfinite(obs).all() and np.isfinite(reward).all()
    assert obs.shape[1] == env.observation_space.shape[0]


def test_an_attacker_leaves_the_line_and_exams_have_none():
    from f1sim.rl.exam import RaceExam
    f = field(0.0, cars=20)
    f.attacks = True
    f.begin()
    for _ in range(100):
        f.step(np.zeros((len(f.mine), 4)))
    assert np.isfinite(f.sim.lateral).all()
    exam = RaceExam(["Spielberg"], CORRECTED, extras=ALL)
    assert not any(field.attacks for field in exam._fields)


def test_the_exam_tells_what_is_no_mark_and_near_misses_need_two_free_seconds():
    from f1sim.rl.exam import NearMisses
    f = field(0.0, cars=5)
    f.present[:] = True
    f.sim.s[:], f.sim.lateral[:] = 1000.0 + 50.0 * np.arange(5), 0.0
    seen = NearMisses(f)
    f._touching[:] = False
    f.sim.s[1] = f.sim.s[0] + f.sim.car.length + 0.3
    seen.look()
    f.sim.s[1] += 20
    for _ in range(round(2.0 / f.sim.dt) + 2):
        seen.look()
    assert seen.count.tolist() == [1, 1, 0, 0, 0]
    f.sim.s[1] -= 20
    seen.look()
    f.hits[0] += 1
    f.sim.s[1] += 20
    for _ in range(round(2.0 / f.sim.dt) + 2):
        seen.look()
    assert seen.count.tolist() == [1, 2, 0, 0, 0]


def test_drs_is_measured_at_the_lines_of_the_real_circuit():
    from f1sim.race.drs_lines import DETECTION_2025
    f = field()
    assert f.aware.detection.tolist() == list(DETECTION_2025["Spielberg"]) and f._lines.eligible.shape[1] == 3


def test_a_rival_brakes_for_the_air_that_it_has_itself():
    f = field(0.0, cars=10)
    from f1sim.sim.dynamics import COND
    f.sim.cond[:, COND["lift_front"]] = np.linspace(0.5, 1.0, 10)
    seats = f.rules._few.sim
    assert np.array_equal(seats.cond, f.sim.cond[f._rivals])


def test_grip_is_felt_only_by_tyres_that_work_hard(sim):
    aware = Awareness(sim)
    sim.cond[:, [COND["grip_front"], COND["grip_rear"]]] = 0.9
    sim.force[:, [FORCE["used_front"], FORCE["used_rear"]]] = np.array([0.2, 1.0, 1.0, 0.2])[:, None]
    for _ in range(60):
        aware.feel.update()
    felt = group(aware.look(), "felt grip")
    assert np.abs(felt[[0, 3]]).max() == 0 and felt[[1, 2]] == pytest.approx(-1.0, abs=0.02)
    aware.feel.restart(1)
    assert group(aware.look(), "felt grip")[1].tolist() == [0, 0] and group(aware.look(), "felt grip")[2, 0] < -0.9
    sim.cond[:, [COND["grip_front"], COND["grip_rear"]]] = 1.0


def test_days_differ_in_temperature_and_the_driver_is_told():
    f = field(1.0, cars=5)
    roads = []
    for _ in range(12):
        f.days.new(1.0, 0.0)
        weather = f.sky.weather
        roads.append(weather.road_temp)
        assert weather.air_temp < weather.road_temp
        assert group(f.cockpit.awareness.look(), "day")[0] == pytest.approx([(weather.air_temp - 25) / 10, (weather.road_temp - 40) / 15], abs=1e-4)
    assert min(roads) < 35 and max(roads) > 45
    f.forget()
    assert f.sky.weather.road_temp == 40.0


def test_a_switch_shows_how_long_it_stays():
    f = field(1.0, cars=5)
    wait = lambda: float(f.observe(np.array([0]))[0, -15])
    assert wait() == 0
    f.step(np.zeros((4, 4)))
    assert wait() == pytest.approx(1.0, abs=0.06)
    for _ in range(10):
        f.step(np.zeros((4, 4)))
    assert wait() == pytest.approx(0.5, abs=0.06)
