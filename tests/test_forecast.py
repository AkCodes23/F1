"""Sky.ahead: the water to expect on the road."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.weather import PUSH_PASS, Sky, Weather


@pytest.mark.parametrize("weather", [Weather(rain=10.0), Weather(rain=0.0, water=0.3), Weather(rain=2.0, water=1.0), Weather()])
def test_the_forecast_agrees_with_the_surface_model(weather):
    sky = Sky(weather)
    BatchSim(["Spielberg"], 1, "f1-2025", effects=[sky])
    expected = sky.ahead(weather.water, np.array([0.0, 300.0]))
    for _ in range(300):
        sky._change_surface(1.0)
    np.testing.assert_allclose(expected, [weather.water, np.median(sky.water)], rtol=0.01, atol=1e-6)


def test_cars_that_push_water_away_are_counted():
    sky = Sky(Weather(water=1.0, road_temp=0.0))
    BatchSim(["Spielberg"], 1, "f1-2025", effects=[sky])
    alone, field = sky.ahead(1.0, 70.0), sky.ahead(1.0, 70.0, passes_per_s=22 / 70.0)
    assert field == pytest.approx(alone * (1 - PUSH_PASS) ** 22, rel=0.02)
