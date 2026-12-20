"""More telemetry: what set-up, weather, engine, race and pit stops report, and the pages that show it."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.car.setup import Setup, tuned
from f1sim.sim.batch import BatchSim
from f1sim.sim.garage import Garage
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.telemetry import Channel, Telemetry, channels
from f1sim.sim.weather import Sky, Weather
from f1sim.viewer.pages import fill, pages

CAR = CARS["f1-2025"]


def titles(listed):
    return [page.title for page in pages(listed)]


def test_the_simple_car_keeps_one_page_and_the_worn_car_gets_more():
    assert titles(channels(CARS["f1"])) == ["Overview"]
    assert titles(channels(CAR, wearing=True))[:4] == ["Overview", "Tyres", "Brakes", "Engine and battery"]


def test_a_page_only_uses_channels_the_simulation_computes():
    for listed in (channels(CARS["f1"]), channels(CAR), channels(CAR, wearing=True)):
        now = {ch.name: 1.0 for ch in listed if ch.modelled}
        for page in pages(listed):
            assert len(page.figures) <= 15 and len(page.charts) <= 4
            for figure in page.figures:
                assert "{" not in fill(figure.pattern, now)
            assert all(name in now for chart in page.charts for name, _ in chart.lines)


def test_without_wear_every_page_fits_under_the_learning_curves():
    assert all(len(page.figures) <= 9 for page in pages(channels(CAR)))


def test_codes_are_shown_as_words_and_missing_values_as_a_dash():
    assert fill("{compound}", {"compound": 1.0}) == "medium"
    assert fill("{gap_ahead:.1f} s", {"gap_ahead": np.nan}) == "- s"


def test_setup_weather_and_engine_settings_are_reported():
    garage, sky, unit = Garage(), Sky(Weather(air_temp=18, rain=4, wind=10, wind_towards=0.0)), PowerUnit()
    sim = BatchSim(["Monza"], 2, "f1-2025", wearing=True, effects=[garage, sky, unit])
    wing = Setup(rear_wing=-0.8, brake_bias=0.6)
    garage.fit(1, wing)
    for c in range(2):
        sim.place(c, s=100.0, speed=70.0)
    telemetry = Telemetry(sim)
    for _ in range(3):
        sim.step(np.tile([0.0, 1.0], (2, 1)))
        telemetry.record()
    first, second = telemetry.latest(0), telemetry.latest(1)
    assert second["wing_rear"] == pytest.approx(-0.8) and first["wing_rear"] == 0
    assert second["brake_bias"] == pytest.approx(60)
    if not sim.drs[1]:
        assert second["aero_balance"] == pytest.approx(100 * tuned(CAR, wing).aero_front)
    assert first["air_temp"] == 18 and first["rain"] == 4 and first["wind_speed"] == pytest.approx(36)
    assert np.hypot(first["headwind"], first["crosswind"]) == pytest.approx(36)
    assert first["ers_used_lap"] > 0 and 0 < first["axle_tyre_grip_front"] <= 110
    assert first["car_mass"] == pytest.approx(sim.mass[0])
    assert "Track and weather" in [p.title for p in pages(telemetry.channels)]


def test_every_channel_is_listed_once():
    sim = BatchSim(["Monza"], 1, "f1-2025", wearing=True, effects=[Garage(), Sky(), PowerUnit()])
    listed = [ch.name for ch in Telemetry(sim).channels]
    assert len(listed) == len(set(listed))


def test_a_race_reports_places_gaps_and_stops():
    from f1sim.viewer.grand_prix import RaceSession
    session = RaceSession("Spielberg", cars=3, laps=2)
    for _ in range(100):
        session.step()
    rows = [session.telemetry.latest(c) for c in range(3)]
    assert sorted(r["position"] for r in rows) == [1, 2, 3]
    leader = next(r for r in rows if r["position"] == 1)
    last = next(r for r in rows if r["position"] == 3)
    assert np.isnan(leader["gap_ahead"]) and np.isnan(last["gap_behind"])
    assert last["gap_leader"] > last["gap_ahead"] > 0 and leader["laps_to_go"] == 2
    assert leader["pit_stops"] == 0 and leader["in_pit"] == 0
    assert {"Race", "Car and aero", "Track and weather"} <= {p.title for p in pages(session.telemetry.channels)}
    assert len(session.standings()) == 3
    old = session.sim
    session.restart()
    assert session.sim is not old and session.race.t < 0  # its lights come on
    old = session.sim
    session.restart()  # just opened: nothing to run again
    assert session.sim is old


def test_engine_page_shows_mguh_direct_power_only_when_modelled():
    base = channels(CAR, wearing=True)
    engine_base = next(p for p in pages(base) if p.title == "Engine and battery")
    assert "MGU-H direct" not in {f.title for f in engine_base.figures}

    unmodelled = (*base, Channel("mguh_direct_power", "ERS", "kW", "direct", None))
    engine_unmodelled = next(p for p in pages(unmodelled) if p.title == "Engine and battery")
    assert "MGU-H direct" not in {f.title for f in engine_unmodelled.figures}

    modelled = (*base, Channel("mguh_direct_power", "ERS", "kW", "direct", lambda p: 0.0))
    engine_modelled = next(p for p in pages(modelled) if p.title == "Engine and battery")
    fig = next(f for f in engine_modelled.figures if f.title == "MGU-H direct")
    assert fill(fig.pattern, {"mguh_direct_power": 42.0}) == "42 kW"


def test_race_session_surfaces_mguh_direct_power_and_dirty_air():
    from f1sim.viewer.grand_prix import RaceSession
    session = RaceSession("Spielberg", cars=2, laps=1)
    for _ in range(5):
        session.step()
    offered = {p.title: {f.title for f in p.figures} for p in pages(session.telemetry.channels)}
    assert "MGU-H direct" in offered["Engine and battery"]
    assert "Dirty air" in offered["Race"]
    now = session.telemetry.latest(0)
    assert np.isfinite(now["mguh_direct_power"]) and np.isfinite(now["dirty_air"])
