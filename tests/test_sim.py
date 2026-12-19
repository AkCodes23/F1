"""Car dynamics, batched simulation and Gymnasium/SB3 environments."""
import time

import numpy as np
import pytest

from f1sim.car.params import CARS, speed_profile
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.track.catalog import load_track

F1 = CARS["f1"]


def one(track="Monza", car=F1, **kw):
    return BatchSim([track], n_cars=1, car=car, **kw)


def run(sim, steer, pedal, seconds):
    for _ in range(int(seconds / sim.dt)):
        sim.step(np.array([[steer, pedal]], dtype=np.float32))


def test_f1_top_speed_and_acceleration_are_realistic():
    sim = one(); sim.place(0, s=0, speed=0)
    sim.free_drive = True  # ignore the track: straight-line test
    run(sim, 0, 1, 2.8)
    assert 22 < sim.v[0] < 33          # ~100 km/h in about 2.6 s
    run(sim, 0, 1, 40)
    assert 88 < sim.v[0] < 100         # 317-360 km/h


def test_braking_from_300_takes_a_realistic_distance_and_never_reverses():
    sim = one(); sim.free_drive = True; sim.place(0, s=0, speed=300 / 3.6)
    x0, y0 = sim.x[0], sim.y[0]
    run(sim, 0, -1, 4)
    assert sim.v[0] == 0
    assert 60 < np.hypot(sim.x[0] - x0, sim.y[0] - y0) < 140


@pytest.mark.parametrize("speed", [15, 40, 80])
def test_cornering_never_exceeds_grip(speed):
    sim = one(); sim.free_drive = True; sim.place(0, s=0, speed=speed)
    run(sim, 1, 0.3, 0.6)
    h, v = sim.heading[0], sim.v[0]
    run(sim, 1, 0.3, 0.05)
    lateral = abs(sim.heading[0] - h) / 0.05 * v
    assert 0.5 * F1.grip(v) < lateral < 1.05 * F1.grip(v)


def test_positive_steer_turns_left():
    sim = one(); sim.free_drive = True; sim.place(0, s=0, speed=30)
    h = sim.heading[0]; run(sim, 0.5, 0, 0.5)
    assert sim.heading[0] > h


def test_cars_are_swappable():
    laps = {}
    for name in CARS:
        t = load_track("Spielberg")
        v, _, lap = speed_profile(t, CARS[name])
        laps[name] = lap
    assert laps["f1"] < laps["gt3"] - 10


@pytest.mark.parametrize("name", ["Suzuka", "YasMarina"])
def test_kernel_projection_matches_the_track_model(name):
    t = load_track(name)
    sim = BatchSim([name], n_cars=50, car=F1)
    rng = np.random.default_rng(0)
    for i, s in enumerate(rng.uniform(0, t.length, 50)):
        lateral = rng.uniform(-4, 4)
        sim.place(i, s=s, lateral=lateral, speed=60)
        p = t.project(sim.x[i], sim.y[i], hint_s=s)
        assert abs(t.wrap_delta(sim.s[i] - p.s)) < 1e-3
        assert sim.lateral[i] == pytest.approx(p.lateral, abs=1e-3)


@pytest.mark.parametrize("name", ["Suzuka", "Spielberg", "Austin"])
def test_scripted_driver_completes_clean_timed_laps(name):
    sim = one(name); sim.place(0, s=0, speed=0)
    driver = CentrelineDriver(sim)
    while sim.laps[0] < 2 and not sim.off[0] and sim.t[0] < 400:
        sim.step(driver.act())
    assert not sim.off[0] and sim.laps[0] == 2
    _, _, ideal = speed_profile(load_track(name), F1)
    assert ideal < sim.last_lap[0] < 1.3 * ideal
    # Lap 1 starts from rest, so the flying lap must be quicker.
    assert sim.last_lap[0] < sim.t[0] - sim.last_lap[0]


def test_leaving_the_track_is_flagged():
    sim = one(); sim.place(0, s=100, speed=60)
    run(sim, 1, 0, 1.5)
    assert sim.off[0]


def test_rays_and_curvature_see_the_road():
    sim = one("Monza"); sim.place(0, s=50, speed=50)
    obs = sim.observe()[0]
    assert np.isfinite(obs).all() and np.abs(obs).max() <= 5
    rays = sim.rays()[0]
    r, l = load_track("Monza").widths_at(50)
    assert rays[0] == pytest.approx(r, abs=0.3) and rays[-1] == pytest.approx(l, abs=0.3)
    assert rays[len(rays) // 2] > 150   # long straight ahead


def test_headless_speed_is_at_least_200x_real_time():
    sim = one("Monza"); sim.place(0, s=0, speed=0)
    driver = CentrelineDriver(sim); sim.step(driver.act()); sim.observe()
    act = driver.act(); t0 = time.perf_counter()
    for _ in range(2000):
        sim.step(act * 0); sim.observe()
    assert 2000 * sim.dt / (time.perf_counter() - t0) > 200


def test_gymnasium_env_passes_the_official_checker():
    from gymnasium.utils.env_checker import check_env
    from f1sim.rl.env import F1Env
    check_env(F1Env("Spielberg"), skip_render_check=True)


def test_vec_env_resets_finished_cars_and_reports_terminal_observation():
    pytest.importorskip("stable_baselines3")
    from f1sim.rl.env import F1VecEnv
    env = F1VecEnv(["Monza", "Suzuka"], n_envs=8, seed=1)
    env.reset(); ended = 0
    for _ in range(400):
        obs, reward, done, infos = env.step(np.tile([1.0, 1.0], (8, 1)))
        for i in np.flatnonzero(done):
            ended += 1
            assert "terminal_observation" in infos[i] and infos[i]["episode"]["l"] > 0
            assert not env.sim.off[i]
    assert ended > 5 and set(env.sim.track_id) == {0, 1}


def test_progress_is_rewarded_and_leaving_the_track_is_punished():
    from f1sim.rl.env import F1Env
    env = F1Env("Monza"); env.reset(seed=0, options={"s": 20, "speed": 60})
    assert env.step(np.array([0, 1], dtype=np.float32))[1] > 0
    while True:
        _, r, terminated, truncated, info = env.step(np.array([1, 0], dtype=np.float32))
        if terminated or truncated:
            break
    assert terminated and r < 0 and info["off_track"]
