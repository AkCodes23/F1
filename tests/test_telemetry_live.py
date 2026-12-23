"""Every value on the telemetry pages, checked against the simulation over a race in changing weather."""
import numpy as np
import pytest

from f1sim.car.team_cars import TeamCar
from f1sim.sim.batch import BatchSim
from f1sim.sim.full import all_effects
from f1sim.sim.motor_2026 import Motor2026
from f1sim.sim.team_cars import TeamCars
from f1sim.sim.telemetry import Telemetry
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.pages import _fields, pages

OFTEN_EMPTY = {"brake_share", "aero_balance", "lift_to_drag", "gap_ahead", "gap_behind", "gap_leader", "pit_call"}
# Not on a page on purpose: on the driver's panel, for the log files, or the same thing in another unit
ELSEWHERE = {"stint", "time", "lap", "lap_time", "sector", "delta", "delta_last", "yaw_rate", "grip_used", "grip_limit", "aero_grip", "distance",
             "x", "y", "offset", "track_angle", "off_track", "drag"}


@pytest.fixture(scope="module")
def race():
    session = RaceSession("Spielberg", cars=4, laps=5, seed=1)
    session.pick_weather(sky="Light rain", wind="Breeze")
    for _ in range(int(150 / session.sim.dt)):
        session.step()
    return session


def shown(telemetry):
    for page in pages(telemetry.channels):
        for chart in page.charts:
            yield from ((name, chart) for name, _ in chart.lines)
            yield from ((name, None) for name in _fields(chart.caption))
        for figure in page.figures:
            yield from ((name, None) for name in _fields(figure.pattern))


def test_no_value_on_a_page_is_blank_without_a_reason(race):
    names = {name for name, _ in shown(race.telemetry)}
    for c in range(race.sim.n_cars):
        log = race.telemetry.table(c)
        blank = [name for name in names - OFTEN_EMPTY if not np.isfinite(log[name][1:]).all()]
        assert not blank, (c, blank)


def test_every_channel_that_is_simulated_is_on_a_page(race):
    simulated = {ch.name for ch in race.telemetry.channels if ch.modelled}
    assert simulated - {name for name, _ in shown(race.telemetry)} == ELSEWHERE & simulated


def test_the_pages_hold_the_channels_of_every_opt_in_effect_too():
    """Effects that a normal race leaves out, and those of the 2026 car. Their channels can be asked for without driving."""
    everything = all_effects(corrected=True, fuel_tank=True, lock_ups=True) + [Motor2026(), TeamCars([TeamCar(), TeamCar()])]
    sim = BatchSim(["Spielberg"], 2, "f1-2025-calibrated", wearing=True, effects=everything[:-2])
    listed = Telemetry(sim).channels + tuple(ch for effect in everything[-2:] for ch in effect.channels())
    simulated = {ch.name for ch in listed if ch.modelled}
    on_pages = {name for page in pages(listed) for figure in page.figures for name in _fields(figure.pattern)}
    on_pages |= {name for page in pages(listed) for chart in page.charts for name, _ in chart.lines}
    assert {"motor_2026", "override", "team_downforce", "weight_front", "wheels_locked"} <= simulated
    assert simulated - on_pages <= ELSEWHERE | {"steer_angle"}


def test_charts_are_wide_enough_for_what_happens(race):
    for name, chart in shown(race.telemetry):
        if chart is None or name.startswith("gap"):
            continue
        values = np.concatenate([race.telemetry.table(c)[name] for c in range(race.sim.n_cars)])
        values = values[np.isfinite(values)]
        outside = np.mean((values < chart.low - 1e-9) | (values > chart.high + 1e-9)) if len(values) else 0.0
        assert outside < 0.02, (name, outside, np.percentile(values, [1, 99]))


def test_the_battery_figures_add_up(race):
    log, p = race.telemetry.table(0), race.sim.condition.car_params[0]
    stored = log["ers_charge"] / 100 * p.store_capacity
    motor = 1e3 * log["ers_deploy"]
    flow = np.where(motor > 0, -motor / p.mguk_efficiency, -motor * p.mguk_efficiency) + 1e3 * log["turbine_power"]
    assert np.diff(stored) == pytest.approx(flow[1:] * race.sim.dt, abs=2.0)


def test_a_car_in_the_pit_lane_shows_a_gear_and_engine_speed_that_fit(race):
    seen = False
    for c in range(race.sim.n_cars):
        log = race.telemetry.table(c)
        slow = (log["speed"] > 40) & (log["speed"] < 81) & (log["throttle"] == 0) & (log["ers_deploy"] == 0)
        seen |= slow.any()
        assert (log["rpm"][log["speed"] < 81] < 13000).all() and (log["gear"][log["speed"] < 60] <= 4).all()
    assert seen


def test_weights_temperatures_and_weather_are_those_of_the_simulation(race):
    sim, state, sky = race.sim, race.sim.condition.state, race.forecast.sky
    for c in np.flatnonzero(race.telemetry.live):
        now = race.telemetry.latest(c)
        assert now["fuel_mass"] == state.fuel[c] and now["car_mass"] == sim.mass[c]
        assert (now["tyre_temp_fl"] + now["tyre_temp_fr"]) / 2 == pytest.approx(state.surface_front[c])
        assert now["axle_tyre_wear_rear"] == pytest.approx(100 * state.wear_rear[c])
        assert now["rain"] == sky.weather.rain and now["track_water"] == sky.depth[c]
        assert now["wind_speed"] == pytest.approx(np.hypot(now["headwind"], now["crosswind"]))


def test_a_full_turn_of_the_heading_is_no_rotation():
    sim = BatchSim(["Monza"], 1)
    sim.place(0, s=100.0, speed=50.0)
    telemetry = Telemetry(sim)
    for k in range(6):
        sim.step(np.array([[0.0, 0.3]]))
        sim.heading[0] += 2 * np.pi * (k == 3)
        telemetry.record()
    assert np.abs(telemetry.table(0)["lat_g"][1:]).max() < 1


def test_a_car_that_is_no_longer_simulated_says_so():
    sim = BatchSim(["Monza"], 2)
    for c in range(2):
        sim.place(c, s=100.0 + 50 * c, speed=50.0)
    telemetry = Telemetry(sim)
    sim.step(np.tile([0.0, 0.3], (2, 1)))
    telemetry.record()
    assert telemetry.live.all()
    stopped = sim.t[1]
    sim.step(np.tile([0.0, 0.3], (2, 1)))
    sim.t[1] = stopped
    telemetry.record()
    assert list(telemetry.live) == [True, False]


def test_a_few_columns_can_be_read_without_the_whole_log(race):
    log = race.telemetry.table(0)
    few = race.telemetry.recent(0, ("speed", "rain"), 30)
    assert set(few) == {"speed", "rain"} and np.array_equal(few["speed"], log["speed"][-30:])


def test_a_car_at_rest_shows_no_speed_or_pedals():
    from f1sim.viewer.timing import at_rest

    now = {"speed": 212.0, "throttle": 80.0, "rpm": 11000.0, "fuel_mass": 12.0}
    assert at_rest(now) == {"speed": 0.0, "throttle": 0.0, "rpm": 0.0, "fuel_mass": 12.0}
    assert now["speed"] == 212.0
