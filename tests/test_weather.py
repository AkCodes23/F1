"""Air, wind, rain and the track surface (sim/weather.py)."""
import warnings

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, NEUTRAL
from f1sim.sim.weather import GREEN_GRIP, Sky, Weather, wet_grip

CAR = CARS["f1-2025"]


def straight(weather, n=1, speed=0.0, wearing=False, **sky):
    effect = Sky(weather, **sky)
    sim = BatchSim(["Monza"], n, CAR, plain=True, wearing=wearing, effects=[effect])
    sim.free_drive = True
    for c in range(n):
        sim.place(c, s=100.0, speed=speed)
    return sim, effect


def felt(sim, effect):
    cond = np.tile(NEUTRAL, (sim.n_cars, 1))
    effect.before(sim, cond, np.zeros((sim.n_cars, 2)))
    return cond


def standard_air(**values):
    """Weather whose air is as dense as the one the car was fitted in."""
    return Weather(**{"air_temp": 17.15, "pressure": 1000.0, **values})


def test_standard_weather_changes_nothing():
    sim, sky = straight(standard_air(), speed=60)
    assert np.allclose(felt(sim, sky), NEUTRAL, atol=1e-3)


def test_thin_air_costs_downforce_and_drag():
    assert Weather(altitude=2240).density < 0.8 * Weather().density
    sim, sky = straight(Weather(altitude=2240), speed=60)
    cond = felt(sim, sky)[0]
    assert cond[COND["drag"]] == cond[COND["lift_front"]] == pytest.approx(Weather(altitude=2240).density / 1.2)


def test_headwind_and_tailwind_depend_on_the_direction_of_the_car():
    sim, sky = straight(standard_air(wind=10.0, wind_towards=0.0), n=2, speed=50)
    sim.heading[:] = [0.0, np.pi]
    cond = felt(sim, sky)
    assert sky.headwind == pytest.approx([-10, 10])
    assert cond[:, COND["drag"]] == pytest.approx([0.8**2, 1.2**2], rel=1e-3)


def test_gusts_change_with_time_and_repeat_with_the_seed():
    def blow(seed):
        sim, sky = straight(standard_air(gusts=5.0), speed=50, seed=seed)
        return [felt(sim, sky)[0, COND["drag"]] for _ in range(40)]
    assert np.std(blow(1)) > 0.01 and blow(1) == blow(1) and blow(1) != blow(2)


def test_each_tread_is_best_in_its_own_water():
    best = [int(np.argmax([wet_grip(depth, 60.0, tread) * dry for tread, dry in enumerate((1.0, 0.95, 0.90))]))
            for depth in (0.0, 0.5, 4.0)]
    assert best == [0, 1, 2]


def test_grip_falls_with_water_and_with_speed():
    depths = wet_grip(np.array([0.0, 0.1, 0.5, 2.0]), 60.0, 0)
    assert depths[0] == 1 and (np.diff(depths) < 0).all()
    assert wet_grip(1.0, 80.0, 1) < wet_grip(1.0, 30.0, 1)


def test_rain_collects_and_dries_again():
    sim, sky = straight(Weather(rain=20.0))
    for _ in range(200):
        felt(sim, sky)
    wet = sky.water.mean()
    sky.change(rain=0.0)
    for _ in range(2000):
        felt(sim, sky)
    assert wet > 0.03 and sky.water.mean() < wet


def laps_over(sim, sky, passes, lateral=0.0):
    for _ in range(passes):
        for s in np.arange(5.0, 500.0, 10.0):
            sim.s[:], sim.lateral[:] = s, lateral
            felt(sim, sky)


def test_driving_rubbers_in_the_line_and_dirties_the_road_beside_it():
    sim, sky = straight(standard_air(rubber=0.0), speed=60)
    start = felt(sim, sky)[0, COND["grip_rear"]]
    laps_over(sim, sky, 60)
    on_line = felt(sim, sky)[0, COND["grip_rear"]]
    sim.lateral[:] = 3.0
    beside = felt(sim, sky)[0, COND["grip_rear"]]
    assert start == pytest.approx(GREEN_GRIP, abs=2e-3)
    assert on_line > start + 0.02 and beside < start
    for field in (sky.bare, sky.marbles):
        assert field.min() >= 0 and field.max() <= 1


def test_a_line_dries_where_cars_drive():
    sim, sky = straight(Weather(water=1.0), speed=60)
    laps_over(sim, sky, 20)
    middle = sky.water.shape[2] // 2
    assert sky.water[0, 10, middle + 1] < 0.6 * sky.water[0, 10, 2]


def test_many_cars_in_one_patch_all_count():
    one, alone = straight(standard_air(rubber=0.0), n=1, speed=60)
    ten, together = straight(standard_air(rubber=0.0), n=10, speed=60)
    felt(one, alone), felt(ten, together)
    assert together.bare.min() == pytest.approx(alone.bare.min() ** 10)


def test_air_and_road_temperature_reach_the_tyres():
    sim, _ = straight(Weather(air_temp=10.0, road_temp=15.0), wearing=True)
    params = sim.condition.car_params[0]
    assert (params.air_temp, params.road_temp) == (10.0, 15.0)


@pytest.mark.parametrize("bad", [{"rain": -1}, {"rubber": 1.5}, {"air_temp": np.nan}, {"pressure": 100}])
def test_impossible_weather_is_rejected(bad):
    with pytest.raises(ValueError):
        Weather(**bad)


def test_the_simple_car_has_no_effects():
    with pytest.raises(ValueError, match="dynamic"):
        BatchSim(["Monza"], 1, "f1", effects=[Sky()])


@pytest.mark.parametrize("depth", [0.0, 0.5, 4.0])
@pytest.mark.parametrize("speed", [0.0, 60.0, 95.0])
def test_wet_grip_emits_no_runtime_warning(depth, speed):
    n = 16
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for tread in (0, 1, 2):
            out = wet_grip(np.full(n, depth), np.full(n, speed), np.full(n, tread, dtype=np.int64))
            assert out.shape == (n,) and np.all(np.isfinite(out))
            assert np.all((out > 0.0) & (out <= 1.0))
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime, [str(w.message) for w in runtime]


def test_wet_grip_handles_mixed_and_tiny_speeds_without_warning():
    depths = np.full(16, 0.5)
    speeds = np.array([0.0, -0.0, 1e-200, 1e-10, 0.5, 1.0, 30.0, 60.0] * 2)
    treads = np.array([0, 1, 2, 0] * 4, dtype=np.int64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = wet_grip(depths, speeds, treads)
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime, [str(w.message) for w in runtime]
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("water", [0.0, 1.0])
@pytest.mark.parametrize("speed", [0.0, 60.0, 95.0])
def test_grip_at_speed_emits_no_runtime_warning(water, speed):
    sim, sky = straight(Weather(water=water), n=16, speed=speed, wearing=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = sky.grip_at_speed(sim, 70.0)
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime, [str(w.message) for w in runtime]
    assert out.shape == (16,) and np.all(np.isfinite(out))
