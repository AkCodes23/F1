"""Downforce and drag of a car that moves sideways, and the DRS flap's travel (sim/airflow.py)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.airflow import Airflow, AirflowParams
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, FORCE, NEUTRAL

CAR = CARS["f1-2025"]


def car_at(speed, effect, sideways=0.0):
    sim = BatchSim(["Monza"], 1, CAR, plain=True, effects=[effect])
    sim.free_drive = True
    sim.place(0, s=0.0, speed=speed)
    sim.vy[0] = sideways
    return sim


def felt(sim, effect, pedal=1.0):
    cond = NEUTRAL[None].copy()
    effect.before(sim, cond, np.array([[0.0, pedal]]))
    return cond[0]


def test_a_car_going_straight_is_unchanged():
    effect = Airflow()
    assert np.array_equal(felt(car_at(70, effect), effect), NEUTRAL)


def test_the_small_angle_of_normal_cornering_is_already_in_the_fitted_car():
    effect = Airflow()
    sim = car_at(60, effect, sideways=60 * np.tan(np.radians(effect.params.free_yaw_deg * 0.9)))
    assert np.array_equal(felt(sim, effect), NEUTRAL)


def test_a_slide_costs_downforce_and_adds_drag_the_same_both_ways():
    effect = Airflow()
    left, right = (felt(car_at(60, effect, sideways=way * 60 * np.tan(np.radians(8))), effect) for way in (1, -1))
    assert np.array_equal(left, right)
    front, rear = left[COND["lift_front"]], left[COND["lift_rear"]]
    total = CAR.aero_front * front + (1 - CAR.aero_front) * rear
    assert total == pytest.approx(0.91, abs=0.01)                    # the published aero map at 8 degrees
    assert front / total == pytest.approx(1.039, abs=0.01)           # and its shift of the balance to the front
    assert left[COND["drag"]] > 1


def test_a_spinning_car_keeps_a_little_downforce():
    effect = Airflow()
    cond = felt(car_at(10, effect, sideways=50.0), effect)
    assert cond[COND["lift_rear"]] == pytest.approx(effect.params.least_lift)


def test_a_standing_car_is_unchanged():
    effect = Airflow()
    assert np.array_equal(felt(car_at(0, effect), effect), NEUTRAL)


def test_the_flap_takes_time_and_ends_where_it_always_did():
    effect = Airflow(AirflowParams(flap_open_s=0.2, flap_close_s=0.2))
    sim, plain = car_at(80, effect), BatchSim(["Monza"], 1, CAR, plain=True)
    plain.free_drive = True
    plain.place(0, s=0.0, speed=80)
    drags = []
    for s in (sim, plain):
        s._drs[:] = True
        column = []
        for _ in range(10):
            s.step(np.array([[0.0, 1.0]]))
            column.append(s.force[0, FORCE["drag"]] / s.v[0] ** 2)
        drags.append(column)
    slow, quick = np.array(drags)
    assert slow[0] > quick[0] * 1.05                      # still mostly shut
    assert slow[-1] == pytest.approx(quick[-1], rel=1e-3)  # fully open in the end


def test_the_flap_shuts_gradually_after_braking():
    effect = Airflow(AirflowParams(flap_open_s=0.1, flap_close_s=0.2))
    sim = car_at(80, effect)
    sim._drs[:] = True
    for _ in range(10):
        sim.step(np.array([[0.0, 1.0]]))
    cond = felt(sim, effect, pedal=-1.0)
    assert cond[COND["drag"]] < 1 and cond[COND["lift_rear"]] < 1


@pytest.mark.parametrize("field, value", [("yaw_lift_rear", -1.0), ("flap_open_s", np.nan), ("least_lift", 1.5)])
def test_impossible_values_are_refused(field, value):
    with pytest.raises(ValueError):
        AirflowParams(**{field: value})
