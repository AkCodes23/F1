"""All optional physics at once: ride height, weather, power unit, tyres, brakes and fuel."""
import numpy as np

from f1sim.car.params import CARS
from f1sim.sim import drivers
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.ride import Ride
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.weather import Sky, Weather

CAR = CARS["f1-2025"]


def everything(weather, n=2, compound="medium"):
    sky, unit = Sky(weather), PowerUnit()
    sim = BatchSim(["Spielberg"], n, CAR, wearing=True, effects=[sky, unit, Ride()])
    for c in range(n):
        sim.fit(c, fuel=40, compound=compound)
        sim.place(c, s=0.0)
    return sim, sky, unit


def drive(sim, seconds, log=None):
    driver = CentrelineDriver(sim)
    for _ in range(int(seconds / sim.dt)):
        sim.step(driver.act())
        if log:
            log.record()


BY_AIR = ("lift_to_drag", "aero_balance")  # empty while the car hardly moves


def test_a_lap_with_everything_on_stays_in_range(monkeypatch):
    # This driver slides at one corner (3.1 km) even with every effect off; only well below the limit is it steady.
    monkeypatch.setattr(drivers, "SPEED_MARGIN", 0.86)
    sim, _, unit = everything(Weather(wind=4.0, wind_towards=1.0, gusts=2.0, rubber=0.5))
    unit.set_mode(1, engine="save", ers="balanced")
    log = Telemetry(sim)
    drive(sim, 100, log)
    assert (sim.laps >= 1).all() and not sim.off.any()
    table = log.table(0)
    for name, values in table.items():
        if name not in ("delta", "delta_last", "long_g", "lat_g", "yaw_rate", "lap_time", "brake_share", *BY_AIR):  # empty before the first lap
            assert np.isfinite(values).all(), name
    assert all(np.isfinite(table[name][table["speed"] > 100]).all() for name in BY_AIR)
    braking = table["brake_power_front"] > 10  # kW; there is no share to speak of without braking
    assert braking.any() and np.isfinite(table["brake_share"][braking]).all()
    assert 50 < np.median(table["brake_share"][braking]) < 75
    assert 5 < table["ride_height_front"].min() and table["ride_height_rear"].max() < 80
    assert 38 < np.nanmedian(table["aero_balance"]) < 50


def test_weather_may_change_while_engine_modes_are_set():
    sim, sky, unit = everything(Weather())
    unit.set_mode(0, engine="save")
    flow = sim.condition.car_params[0].max_fuel_flow
    sky.change(rain=10.0, air_temp=12.0)
    assert sim.condition.car_params[0].max_fuel_flow == flow < sim.condition.car_params[1].max_fuel_flow
    assert sim.condition.car_params[0].air_temp == 12.0


def test_rain_cools_the_tyres():
    surfaces = []
    for water in (0.0, 0.3):
        sim, _, _ = everything(Weather(water=water), n=1, compound="intermediate")
        sim.fit(0, fuel=40, compound="intermediate", tyre_temp=90)
        sim.place(0, s=0.0, speed=40.0)
        sim.free_drive = True
        for _ in range(100):
            sim.step(np.array([[0.0, 0.3]]))
        surfaces.append(float(sim.condition.state.surface_rear[0]))
    assert surfaces[1] < surfaces[0] - 3
