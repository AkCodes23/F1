"""Cars of different teams (car/team_cars.py, sim/team_cars.py) and drivers who plan with their own car (sim/own_plans.py)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED
from f1sim.car.team_cars import SAME, TEAM_CARS, TeamCar
from f1sim.race.roster import TEAMS, driver_gaps, field_cars
from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver, Plan
from f1sim.sim.own_plans import fit_plans, planner, road_under
from f1sim.sim.team_cars import TeamCars
from f1sim.track.road import load_road

CAR = CARS[CORRECTED]


def straight(cars, seconds=4.0, speed=70.0, pedal=1.0, **more):
    sim = BatchSim(["Monza"], len(cars), CAR, plain=True, effects=[TeamCars(cars)], **more)
    for c in range(len(cars)):
        sim.place(c, s=0.0, speed=speed)
    sim.free_drive = True
    for _ in range(round(seconds / sim.dt)):
        sim.step(np.tile([0.0, pedal], (len(cars), 1)))
    return sim


def test_every_team_of_the_grid_has_a_car_and_two_drivers():
    assert set(TEAM_CARS) == {team.team for team in TEAMS}
    cars, gaps = field_cars(16), driver_gaps(16)
    assert len(cars) == 16 and cars[0] is cars[8] is TEAM_CARS["Red Bull"]
    assert gaps[0] == 0 and gaps[8] == TEAM_CARS["Red Bull"].drivers[1]
    assert field_cars(22) == (SAME,) * 22 and not driver_gaps(22).any()


def test_a_team_without_differences_drives_to_the_last_bit_as_the_standard_car():
    plain = BatchSim(["Monza"], 1, CAR, plain=True)
    plain.free_drive = True
    plain.place(0, s=0.0, speed=70.0)
    for _ in range(80):
        plain.step(np.array([[0.0, 1.0]]))
    assert straight([SAME]).v[0] == plain.v[0]


def test_drag_and_power_show_on_a_straight_and_downforce_when_braking():
    v = straight([SAME, TeamCar(drag=5), TeamCar(power=5)]).v
    assert v[1] < v[0] - 0.3 and v[2] > v[0] + 0.3
    v = straight([SAME, TeamCar(low=-10, high=-10)], seconds=1.0, speed=85.0, pedal=-1.0).v
    assert v[1] > v[0] + 0.5


def test_downforce_changes_from_the_low_to_the_high_value_with_speed():
    car = TeamCar(low=-6, high=2)
    assert car.downforce([10.0, 100.0]).tolist() == pytest.approx([0.94, 1.02])
    assert 0.94 < car.downforce(50.0) < 1.02


def test_a_team_that_wears_its_tyres_wears_them_faster():
    sim = straight([SAME, TeamCar(wear=10)], seconds=2.0, speed=85.0, pedal=-1.0, wearing=True)
    wear = sim.condition.state.wear_front
    assert wear[1] / wear[0] == pytest.approx(1.1, abs=0.01)


def test_impossible_cars_are_refused():
    for wrong in ({"drag": 30}, {"power": float("nan")}, {"drivers": (0.0, 5.0)}, {"drivers": (1.0,)}):
        with pytest.raises(ValueError):
            TeamCar(**wrong)
    with pytest.raises(ValueError):
        BatchSim(["Monza"], 3, CAR, effects=[TeamCars([SAME, SAME])])


def test_the_compiled_plan_is_the_plan_of_the_expert():
    for car, near in ((CAR, 1e-9), (CARS["f1-2025"], 0.15)):   # the corrected car has a planner of its own, sim/limit_plan.py
        (speeds_on, limits_of), road, plan = planner(car), load_road("Spielberg", car), Plan("Spielberg", car, 0.9)
        v, a, _ = speeds_on(plan.line, road_under(road, car, plan.line), limits_of(car), 0.9)
        assert np.abs(v - plan.speed).max() < near and np.abs(a - plan.accel).max() < 7 * near


def drive(teams, own, level):
    """The second lap of each car, or None when one leaves the road."""
    sim = BatchSim(["Spielberg"], len(teams), CAR, effects=[TeamCars(teams)])
    driver = ExpertDriver(sim, levels=[[Plan("Spielberg", CAR, level)]])
    if own:
        fit_plans(driver, load_road("Spielberg", CAR), [CAR] * len(teams), teams)
    while (sim.laps < 2).any() and sim.t.max() < 200:
        sim.step(driver.act())
        if sim.off.any():
            return None
    assert (sim.laps >= 2).all()
    return sim.last_lap.copy()


LEVEL = 0.98   # of the grip everywhere: without practice (sim/practice.py) no driver holds all of it in every corner


def test_a_driver_uses_what_its_own_car_can_do():
    teams = [SAME, TeamCar(power=3), TeamCar(low=-8, high=-8)]
    own, plan, (speeds_on, limits_of) = drive(teams, True, LEVEL), Plan("Spielberg", CAR, LEVEL), planner(CAR)
    under = road_under(load_road("Spielberg", CAR), CAR, plan.line)
    ideal = np.array([speeds_on(plan.line, under, limits_of(CAR, team), LEVEL)[2] for team in teams])
    gaps = 100 * (own / own[0] - 1)
    assert gaps[1:] == pytest.approx(100 * (ideal[1:] / ideal[0] - 1), rel=0.35)
    # At the limit the plan of the standard car is too fast for the one with less downforce: it leaves the road. Since the driver of
    # 2026-12-23 steers by the slip of the tyres it is not slower on that plan with grip in hand (0.95), as the older one was.
    assert drive(teams, False, LEVEL) is None
