"""Wind from the side: it pushes the car, turns its nose into the wind and takes downforce (sim/airflow.py with sim/weather.py)."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.race.race import Race
from f1sim.race.wind_sense import grip_in_wind
from f1sim.sim.airflow import Airflow
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, NEUTRAL
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.weather import Sky, Weather

CAR = race_car(CORRECTED, "Monza")


def straight_run(wind, side=1, seconds=2.0, speed=70.0, airflow=True):
    """Hands off the wheel on a flat road; the wind blows to the car's left for side=1."""
    sky = Sky(Weather(wind=wind))
    sim = BatchSim(["Monza"], 1, CAR, plain=True, effects=[sky] + [Airflow()] * airflow)
    sim.free_drive = True
    sim.place(0, s=100.0, speed=speed)
    start = sim.heading[0]
    sky.weather = Weather(wind=wind, wind_towards=start + side * np.pi / 2)
    origin = np.array([sim.x[0], sim.y[0]])
    for _ in range(int(seconds / sim.dt)):
        sim.step(np.array([[0.0, 0.3]]))
    moved = np.array([sim.x[0], sim.y[0]]) - origin
    left = moved @ [-np.sin(start), np.cos(start)]
    return sim, sim.heading[0] - start, left


def blown_on(sim):
    """What the effects make of the air at this moment: one row of the physics' multipliers."""
    cond, pedals = NEUTRAL[None].copy(), np.array([[0.0, 0.3]])
    for effect in sim.effects:
        effect.before(sim, cond, pedals)
    return cond[0]


def test_still_air_changes_nothing():
    calm, turned, moved = straight_run(0.0)
    plain, _, _ = straight_run(0.0, airflow=False)
    assert turned == 0 and abs(moved) < 1e-6
    assert calm.v[0] == plain.v[0] and calm.x[0] == plain.x[0]


def test_the_nose_turns_into_the_wind_and_the_same_on_both_sides():
    _, left, _ = straight_run(8.0)
    _, right, _ = straight_run(8.0, side=-1)
    assert np.radians(-20) < left < np.radians(-0.1)  # blown to the left, the car turns to the right
    assert right == pytest.approx(-left, rel=0.05)


def test_the_push_is_a_believable_share_of_the_weight():
    effect, sky = Airflow(), Sky(Weather(wind=10.0))
    sim = BatchSim(["Monza"], 1, CAR, plain=True, effects=[sky, effect])
    sim.free_drive = True
    sim.place(0, s=100.0, speed=70.0)
    sky.weather = Weather(wind=10.0, wind_towards=sim.heading[0] + np.pi / 2)
    cond = blown_on(sim)
    assert 0.05 < cond[COND["side_push"]] / (CAR.mass * 9.81) < 0.3
    assert cond[COND["yaw_push"]] < 0


def test_crosswind_costs_downforce_mostly_at_the_rear():
    windy, _, _ = straight_run(12.0, seconds=0.2)
    calm, _, _ = straight_run(0.0, seconds=0.2)
    windy, calm = blown_on(windy), blown_on(calm)
    front, rear = (windy[COND[k]] / calm[COND[k]] for k in ("lift_front", "lift_rear"))
    assert rear < front < 1.0
    assert 0.8 < rear < 0.97


def test_a_car_standing_in_the_wind_stays_where_it_is():
    sim, turned, moved = straight_run(15.0, speed=0.0, seconds=0.5)
    assert abs(moved) < 0.2


def test_telemetry_shows_the_side_force():
    sim, _, _ = straight_run(8.0, seconds=0.2)
    telemetry = Telemetry(sim)
    sim.step(np.array([[0.0, 0.3]]))
    telemetry.record()
    now = telemetry.latest(0)
    assert now["side_force"] == pytest.approx(sim.effects[1].push[0] / 1e3) and now["side_force"] > 0.1
    assert 0 < abs(now["air_angle"]) < 15


def test_drivers_expect_less_grip_before_a_corner_with_the_wind_behind_them():
    from f1sim.sim.full import all_effects
    race = Race("Monza", 2, 1, CAR, wearing=True, effects=all_effects(Weather(), corrected=True))
    speeds = np.full(len(race.sim.tracks[0].s), 50.0)
    calm = grip_in_wind(race.sim, speeds, Weather())
    windy = grip_in_wind(race.sim, speeds, Weather(wind=8.0))
    assert np.array_equal(calm, np.ones_like(calm))
    assert 0.6 < windy.min() < 0.9 and windy.max() <= 1.0
