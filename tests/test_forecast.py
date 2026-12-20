"""Weather that is picked during a race and comes on slowly."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.forecast import CHANGE_S, SKIES, WINDS, Forecast
from f1sim.sim.weather import Sky, Weather


def make(weather=Weather()):
    sky = Sky(weather)
    sim = BatchSim(["Spielberg"], 2, "f1-2025", wearing=True, effects=[sky])
    return sim, sky, Forecast(sky)


def watch(forecast, sky, start=0.0, seconds=CHANGE_S, every=1.0):
    seen = []
    for t in np.arange(start, start + seconds + every, every):
        forecast.update(t)
        seen.append(sky.weather)
    return seen


def test_nothing_changes_until_something_is_picked():
    _, sky, forecast = make()
    before = sky.weather
    watch(forecast, sky)
    assert sky.weather is before and forecast.left(50.0) == 0.0


def test_rain_comes_slowly_and_behind_the_clouds():
    _, sky, forecast = make()
    forecast.pick(0.0, sky="Heavy rain")
    seen = watch(forecast, sky)
    rain, cloud = np.array([w.rain for w in seen]), np.array([w.cloud for w in seen])
    assert rain[0] == 0 and rain[-1] == pytest.approx(SKIES["Heavy rain"].rain)
    assert np.all(np.diff(rain) >= 0) and np.diff(rain).max() < 0.03 * rain[-1]
    assert cloud[np.flatnonzero(rain > 0)[0]] > 0.4
    assert seen[-1].road_temp == pytest.approx(SKIES["Heavy rain"].road_temp)


def test_rain_stops_before_the_sky_clears():
    _, sky, forecast = make(Weather(rain=4.0, cloud=1.0, water=0.5))
    forecast.pick(0.0, sky="Sunny")
    seen = watch(forecast, sky)
    stopped = next(w for w in seen if w.rain == 0)
    assert stopped.cloud > 0.4 and seen[-1].cloud == 0


def test_a_new_choice_starts_from_the_weather_of_that_moment():
    _, sky, forecast = make()
    forecast.pick(0.0, sky="Rain")
    watch(forecast, sky, seconds=150)
    halfway = sky.weather
    assert 0 < halfway.rain < SKIES["Rain"].rain
    forecast.pick(150.0, sky="Cloudy")
    forecast.update(151.0)
    assert sky.weather.rain == pytest.approx(halfway.rain, abs=0.1)
    watch(forecast, sky, 151.0)
    assert sky.weather.rain == 0 and forecast.left(1000.0) == 0.0


def test_wind_is_picked_apart_from_the_sky():
    _, sky, forecast = make(Weather(rain=2.0))
    forecast.pick(0.0, wind="Strong")
    watch(forecast, sky)
    assert sky.weather.wind == WINDS["Strong"].wind and sky.weather.gusts > 0 and sky.weather.rain == 2.0
    forecast.pick(500.0, sky="Sunny")
    watch(forecast, sky, 500.0)
    assert sky.weather.wind == WINDS["Strong"].wind and sky.weather.rain == 0


def test_the_two_choices_can_overlap():
    _, sky, forecast = make()
    forecast.pick(0.0, sky="Rain")
    watch(forecast, sky, seconds=100)
    forecast.pick(100.0, wind="Breeze")
    watch(forecast, sky, 100.0, CHANGE_S - 100)
    assert sky.weather.rain == pytest.approx(SKIES["Rain"].rain)  # on time, not started anew
    assert 0 < sky.weather.wind < WINDS["Breeze"].wind


def test_unknown_weather_is_refused():
    _, _, forecast = make()
    with pytest.raises(ValueError, match="Snow"):
        forecast.pick(0.0, sky="Snow")


def test_in_a_race_the_road_gets_wet_and_the_grip_goes_bit_by_bit():
    from f1sim.viewer.grand_prix import RaceSession

    session = RaceSession("Spielberg", cars=2, laps=9)
    while session.race.t < 0:  # the lights are on
        session.step()
    session.pick_weather(sky="Rain")
    sky, water = session.forecast.sky, []
    for _ in range(int((CHANGE_S + 20) / session.sim.dt)):
        session.step()
        water.append(sky.water[0].mean())
    water = np.array(water)
    assert water[0] == 0 and water[-1] > 0.05 and np.diff(water).max() < 0.002
    assert 0.3 < sky.grip.max() < 0.95  # on slicks, after four minutes


def test_rule_drivers_are_named_for_what_they_are():
    from f1sim.viewer.grand_prix import RaceSession

    assert [row.name for row in RaceSession("Spielberg", cars=3, laps=1).tower()] == ["Rules 1", "Rules 2", "Rules 3"]
