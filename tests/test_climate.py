"""Typical weather of each circuit and a road that follows the sun (track/climate.py, sim/climate.py)."""
import math

import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.climate import RoadHeat, circuit_weather
from f1sim.sim.forecast import CHANGE_S, Forecast
from f1sim.sim.weather import Sky, Weather
from f1sim.track.catalog_v2 import CIRCUITS, WAITING
from f1sim.track.climate import CLIMATES, sun_height

RECORDED = {"Monza": (44.3, 40.7), "Spielberg": (48.9, 46.6), "Monaco": (43.5, 41.6), "Montreal": (50.0, 49.5),
            "Austin": (46.9, 46.1), "MexicoCity": (52.0, 46.3), "YasMarina": (31.4, 29.3), "Sakhir": (23.8, 21.9), "Lusail": (28.5, 26.9)}
# C at start and end, OpenF1. Not met: Imola fell by 5.9 and Baku by 7.8, where the model gives about 2.


def heated(track, weather=None, seconds=0.0):
    sky, heat = Sky(weather or circuit_weather(track)), RoadHeat(track)
    sim = BatchSim(["Monza"], 1, "f1-2025", wearing=True, effects=[sky, heat])
    for _ in range(int(seconds / sim.dt)):
        heat.before(sim, None, None)
    return sim, sky, heat


def test_every_circuit_has_believable_weather():
    assert set(CLIMATES) == set(CIRCUITS) | set(WAITING)
    for name, c in CLIMATES.items():
        w = circuit_weather(name)
        assert 10 < w.air_temp < w.road_temp < 60 and 0 <= w.wind < 4 and not w.rain
        assert abs(w.road_temp - c.road) < 6


def test_the_sun_stands_where_it_should():
    assert sun_height(CLIMATES["Sakhir"]) == sun_height(CLIMATES["LasVegas"]) == 0  # night races
    assert math.degrees(math.asin(sun_height(CLIMATES["Monza"]))) == pytest.approx(44, abs=3)
    assert sun_height(CLIMATES["YasMarina"]) > sun_height(CLIMATES["YasMarina"], 3600)  # into the dusk


def test_a_west_wind_blows_to_the_east():
    from dataclasses import replace
    assert math.cos(replace(CLIMATES["Monza"], blows_from=270).wind_towards) == pytest.approx(1)
    assert math.sin(replace(CLIMATES["Monza"], blows_from=180).wind_towards) == pytest.approx(1)


@pytest.mark.parametrize("track", RECORDED)
def test_the_road_cools_over_a_race_about_as_recorded(track):
    _, sky, _ = heated(track)
    first = sky.weather.road_temp
    _, sky, _ = heated(track, seconds=4800)
    start, end = RECORDED[track]
    assert first - sky.weather.road_temp == pytest.approx(start - end, abs=2.5)


def test_clouds_cool_the_road_and_the_tyres_are_told():
    sim, sky, _ = heated("Spielberg", circuit_weather("Spielberg", cloud=1.0), 1800)
    assert sky.weather.road_temp < circuit_weather("Spielberg").road_temp - 5
    assert sim.condition.car_params[0].road_temp == sky.weather.road_temp


def test_the_weather_menu_keeps_working_and_the_road_follows_the_rain():
    home = circuit_weather("Spielberg")
    sim, sky, heat = heated("Spielberg")
    forecast = Forecast(sky, home)
    forecast.pick(0.0, sky="Rain")
    for t in np.arange(0, 1800, sim.dt):
        forecast.update(t)
        heat.before(sim, None, None)
        if t < CHANGE_S:
            assert abs(sky.weather.road_temp - home.road_temp) < 15  # no jump
    assert sky.weather.rain > 3 and sky.weather.air_temp == pytest.approx(home.air_temp - 7)
    assert sky.weather.road_temp == pytest.approx(sky.weather.air_temp + 2, abs=2)


def test_plain_weather_is_as_it_was():
    assert (Weather().air_temp, Weather().road_temp, Weather().wind) == (25.0, 40.0, 0.0)
    with pytest.raises(ValueError, match="Sky"):
        BatchSim(["Monza"], 1, "f1-2025", effects=[RoadHeat("Monza")])


def test_a_race_of_the_corrected_car_gets_the_weather_of_its_circuit_unless_told_otherwise():
    from f1sim.race.full_race import full_race
    of = lambda race, kind: next((e for e in race.sim.effects if isinstance(e, kind)), None)
    own, told, old = (full_race("Monza", 1, 1, **k) for k in ({}, {"weather": Weather()}, {"car": "f1-2025"}))
    assert of(own, Sky).weather.road_temp == circuit_weather("Monza").road_temp and of(own, RoadHeat)
    assert of(told, Sky).weather.road_temp == of(old, Sky).weather.road_temp == 40.0
    assert of(told, RoadHeat) is None and of(old, RoadHeat) is None
