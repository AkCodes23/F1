"""The dynamic car: tyres that slide, aero, gearbox and weight transfer, and its place in BatchSim."""
import numpy as np
import pytest

from f1sim.car.dynamic import DynamicCar
from f1sim.car.params import CARS, GRAVITY, speed_profile
from f1sim.sim import dynamics
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.track.road import load_road

CAR = CARS["f1-2025"]


def straight(speed=0.0, **kw):
    sim = BatchSim(["Monza"], 1, CAR, plain=True)
    sim.free_drive = True
    sim.place(0, s=0, speed=speed, **kw)
    return sim


def run(sim, steer, pedal, seconds):
    for _ in range(int(round(seconds / sim.dt))):
        sim.step(np.array([[steer, pedal]]))


def time_to(sim, speed, pedal=1.0):
    while (sim.v[0] < speed) if pedal > 0 else (sim.v[0] > speed):
        sim.step(np.array([[0.0, pedal]]))
        assert sim.t[0] < 60
    return sim.t[0]


def test_acceleration_matches_published_f1_figures():
    """Commonly quoted: 0-100 km/h in about 2.6 s, 0-200 in about 4.5-5.5 s."""
    assert 2.0 < time_to(straight(), 100 / 3.6) < 3.1
    assert 4.0 < time_to(straight(), 200 / 3.6) < 5.8


def test_top_speed_is_realistic_and_drs_raises_it():
    sim = straight(80)
    run(sim, 0, 1, 30)
    closed = sim.v[0] * 3.6
    sim._drs[:] = True
    run(sim, 0, 1, 30)
    assert 305 < closed < 345
    assert 8 < sim.v[0] * 3.6 - closed < 35


def test_drs_shuts_when_braking():
    sim = straight(80)
    sim._drs[:] = True
    run(sim, 0, 1, 0.2)
    assert sim.drs[0]
    run(sim, 0, -0.5, 0.1)
    assert not sim.drs[0]


def test_braking_from_300_is_about_5g_and_stops_without_reversing():
    sim = straight(300 / 3.6)
    x0, y0 = sim.x[0], sim.y[0]
    v0 = sim.v[0]
    run(sim, 0, -1, 0.2)
    assert 4.0 < (v0 - sim.v[0]) / 0.2 / GRAVITY < 6.5
    run(sim, 0, -1, 5)
    assert sim.v[0] == 0 and abs(sim.vy[0]) < 1e-6
    assert 60 < np.hypot(sim.x[0] - x0, sim.y[0] - y0) < 130


@pytest.mark.parametrize("speed, low, high", [(20, 1.6, 2.6), (45, 2.4, 4.3), (75, 4.2, 6.5)])
def test_steady_cornering_grip_grows_with_speed(speed, low, high):
    """Real laps in data/reference: about 2.3 g at 70 km/h, up to 4.1 g at 160 and 5 to 6 g in fast corners."""
    best = 0.0
    for steer in np.linspace(0.2, 1.0, 9):
        sim = straight(speed)
        for _ in range(30):  # hold the speed
            sim.step(np.array([[steer, np.clip(0.5 * (speed - sim.v[0]), -1, 1)]]))
        if abs(np.degrees(np.arctan2(sim.vy[0], sim.v[0]))) < 8:
            best = max(best, abs(sim.yaw_rate[0]) * sim.v[0] / GRAVITY)
    assert low < best < high


def test_envelope_agrees_with_the_simulated_car():
    """`grip` is the steady cornering limit used for spawn speeds and the ideal lap."""
    for speed in (25.0, 50.0, 75.0):
        best = 0.0
        for steer in np.linspace(0.2, 1.0, 17):
            sim = straight(speed)
            for _ in range(30):
                sim.step(np.array([[steer, np.clip(0.5 * (speed - sim.v[0]), -1, 1)]]))
            if abs(sim.vy[0]) < 0.15 * sim.v[0]:
                best = max(best, abs(sim.yaw_rate[0]) * sim.v[0])
        assert best == pytest.approx(CAR.grip(speed), rel=0.15)


def test_positive_steer_turns_left_and_the_mirror_turns_right():
    a, b = straight(40), straight(40)
    h = a.heading[0]
    run(a, 0.4, 0.2, 0.6), run(b, -0.4, 0.2, 0.6)
    assert a.heading[0] > h + 0.05
    assert a.heading[0] - h == pytest.approx(h - b.heading[0], abs=1e-9)


def test_full_throttle_in_a_slow_corner_makes_the_rear_slide():
    gentle, greedy = straight(22), straight(22)
    run(gentle, 0.6, 0.15, 1.0), run(greedy, 0.6, 1.0, 1.0)
    slide = lambda sim: abs(np.degrees(np.arctan2(sim.vy[0], max(sim.v[0], 1.0))))
    assert slide(greedy) > slide(gentle) + 3


@pytest.mark.parametrize("steer", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("pedal", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("speed", [0.0, 0.5, 4.0, 12.0, 40.0, 95.0])
def test_state_stays_finite_and_never_reverses(speed, pedal, steer):
    sim = straight(speed)
    for _ in range(100):
        sim.step(np.array([[steer, pedal]]))
        state = np.array([sim.x[0], sim.y[0], sim.heading[0], sim.v[0], sim.vy[0], sim.yaw_rate[0]])
        assert np.isfinite(state).all() and abs(sim.vy[0]) < 110 and abs(sim.yaw_rate[0]) < 12
    if speed == 0.0 and pedal <= 0:
        assert sim.v[0] == 0 and sim.travelled[0] == pytest.approx(0, abs=1e-6)


def test_coasting_never_gains_energy():
    for yaw in (0.0, 0.5, 1.5, 3.0):
        sim = straight(60)
        sim.heading[0] += 0.0
        sim.yaw_rate[0] = yaw
        energy = lambda: 0.5 * CAR.mass * (sim.v[0] ** 2 + sim.vy[0] ** 2) + 0.5 * CAR.yaw_inertia * sim.yaw_rate[0] ** 2
        before = energy()
        for _ in range(100):
            sim.step(np.array([[0.0, 0.0]]))
            assert energy() <= before * (1 + 1e-6)
            before = energy()


def test_result_does_not_depend_on_the_inner_step():
    """A swerve that stays in control; once a car spins, tiny differences grow and no step size agrees."""
    import dataclasses
    fine = dataclasses.replace(CAR, substeps=CAR.substeps * 4)
    ends = []
    for car in (CAR, fine):
        sim = BatchSim(["Monza"], 1, car, plain=True)
        sim.free_drive = True
        sim.place(0, s=0, speed=60)
        for steer, pedal in ((0.3, 0.5), (-0.3, 0.2), (0.0, -0.3), (0.4, 0.0)):
            for _ in range(10):
                sim.step(np.array([[steer, pedal]]))
        ends.append((sim.x[0], sim.y[0], sim.v[0]))
    assert ends[0] == pytest.approx(ends[1], abs=0.6)


def test_gears_go_up_with_speed_and_the_engine_stays_in_its_range():
    sim = straight(0)
    gears = []
    for _ in range(300):
        sim.step(np.array([[0.0, 1.0]]))
        gears.append(int(sim.gear[0]))
        if sim.v[0] > 20:
            assert 6000 < sim.rpm[0] < 13000
    assert gears[0] == 1 and gears[-1] == 8 and all(b - a in (0, 1) for a, b in zip(gears, gears[1:]))
    run(sim, 0, -1, 2.5)
    assert sim.gear[0] <= 3


def test_observation_adds_what_is_needed_to_catch_a_slide():
    simple, sim = BatchSim(["Monza"], 1, "f1"), straight(40)
    assert simple.observe().shape == (1, 28)
    quiet = sim.observe()[0].copy()
    sim.vy[0], sim.yaw_rate[0] = -4.0, 0.8
    sliding = sim.observe()[0]
    assert len(sliding) == sim.obs_size > 28
    assert np.isfinite(sliding).all() and np.abs(sliding).max() <= 5
    assert (sliding[:28] == quiet[:28]).all() and not (sliding[28:] == quiet[28:]).all()


@pytest.mark.parametrize("track", ["Spielberg", "Suzuka"])
def test_scripted_driver_laps_cleanly(track):
    sim = BatchSim([track], 1, CAR)
    driver = CentrelineDriver(sim)
    while sim.laps[0] < 2 and not sim.off[0] and sim.t[0] < 400:
        sim.step(driver.act())
    assert not sim.off[0] and sim.laps[0] == 2
    ideal = speed_profile(load_road(track, CAR).track, CAR)[2]
    assert ideal < sim.last_lap[0] < 1.35 * ideal


def test_training_environment_accepts_the_dynamic_car():
    pytest.importorskip("stable_baselines3")
    from f1sim.rl.env import F1Env, F1VecEnv
    env = F1VecEnv(["Monza"], 4, car="f1-2025", seed=0)
    obs = env.reset()
    assert obs.shape == (4, env.sim.obs_size) == (4, *env.observation_space.shape)
    for _ in range(100):
        obs, *_ = env.step(np.tile([0.1, 0.5], (4, 1)))
    assert np.isfinite(obs).all()
    from gymnasium.utils.env_checker import check_env
    check_env(F1Env("Spielberg", car="f1-2025"), skip_render_check=True)


def stop_from(name, kmh=300.0):
    """(seconds, hardest share of grip used by an axle) of a full stop on flat road."""
    sim = BatchSim(["Monza"], 1, name, plain=True)
    sim.place(0, s=0.0)
    sim.v[0], sim.gear[0], used = kmh / 3.6, 8, 0.0
    sim.free_drive = True
    while sim.v[0] > 1.0:
        sim.step(np.array([[0.0, -1.0]]))
        used = max(used, sim.force[0, dynamics.FORCE["used_front"]], sim.force[0, dynamics.FORCE["used_rear"]])
    return sim.t[0], used


def test_the_calibrated_car_brakes_less_hard_and_still_uses_its_tyres_up():
    old, new = stop_from("f1-2025"), stop_from("f1-2025-calibrated")
    assert 1.2 < new[0] / old[0] < 1.5
    assert old[1] == pytest.approx(0.95, abs=0.01) and new[1] == pytest.approx(0.95, abs=0.01)


def test_its_planned_braking_is_what_it_can_do():
    car = CARS["f1-2025-calibrated"]
    sim = BatchSim(["Monza"], 1, "f1-2025-calibrated", plain=True)
    sim.place(0, s=0.0)
    sim.v[0], sim.gear[0] = 60.0, 7
    for _ in range(10):
        sim.step(np.array([[0.0, -1.0]]))
    assert -sim.force[0, dynamics.FORCE["ax"]] == pytest.approx(car.slowing_down(sim.v[0], 1.0), rel=0.05)


@pytest.mark.parametrize("share", [0.0, 1.0, np.nan])
def test_an_impossible_braking_share_is_refused(share):
    with pytest.raises(ValueError):
        DynamicCar(brake_grip=share)
