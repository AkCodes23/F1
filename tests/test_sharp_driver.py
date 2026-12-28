"""The driver of the corrected car: his plan, his practice, his hands, and the room he leaves (sim/limit_plan.py and on)."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.race.drivers import RaceDrivers
from f1sim.race.easing import BACK_MPS, Held
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE
from f1sim.race.room import SIDE_ROOM_M, beside
from f1sim.sim import practice
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, FORCE
from f1sim.sim.expert import ExpertDriver, plan_for, sharp_line
from f1sim.sim.limit_plan import KEPT_M, edges, is_sharp
from f1sim.sim.limits import metres_beyond
from f1sim.sim.practice import World
from f1sim.sim.runoff import RunOff
from f1sim.track.road import load_road
from f1sim.validate import REFERENCE
from f1sim.validate_car import ideal_on

CAR = race_car("f1-2025-calibrated", "Spielberg")


def test_only_the_corrected_cars_are_driven_this_way():
    assert [is_sharp(CARS[name]) for name in ("f1", "gt3", "f1-2025", "f1-2025-calibrated", "f1-2026")] == [False] * 3 + [True] * 2
    assert ExpertDriver(BatchSim(["Spielberg"], 1, "f1-2025")).hands is None


@pytest.mark.skipif(not (REFERENCE / "Spielberg.csv").exists(), reason="the ideal lap opens its flap where a real lap did (tools/fetch_real_laps.py)")
def test_alone_he_is_within_one_and_a_half_percent_of_the_cars_ideal_lap_and_keeps_the_track_limits():
    sim = BatchSim(["Spielberg"], 1, CAR, effects=[RunOff()])
    driver, widest, most = ExpertDriver(sim), -9.0, 0.0
    while sim.laps[0] < 2 and not sim.off[0] and sim.t[0] < 200:
        sim.step(driver.act())
        widest, most = max(widest, metres_beyond(sim)[0]), max(most, abs(sim.force[0, 3]))
    assert sim.laps[0] == 2 and widest < 0.8 and np.degrees(most) < 10
    # 0.8% until 2026-12-23, 1.2% with less friction: most of it is his line, which keeps off the deep kerbs that the ideal lap runs over
    assert sim.last_lap[0] < 1.015 * ideal_on("Spielberg", CAR, 0.0).lap_s


def test_he_uses_the_road_up_to_the_line_but_keeps_off_deep_kerbs_walls_and_grass():
    road = load_road("Spielberg", CAR)
    assert min(side.min() for side in edges(road, CAR)) == pytest.approx(KEPT_M)
    assert max(side.max() for side in edges(road, CAR)) > 0.5                     # its double kerbs are 5 cm deep
    assert min(side.min() for side in edges(road, CAR, ground=False)) > 0.8       # no wheel on the grass
    assert min(side.min() for side in edges(load_road("Monaco", CAR), CAR)) >= 0.5 * CAR.width


def test_practice_takes_the_fastest_share_below_which_nothing_went_wrong():
    shares = np.linspace(0.9, 1.0, 11)
    seconds, well = (shares - 0.96) ** 2, np.ones(11, dtype=bool)
    assert practice._fastest(shares, seconds, well) == pytest.approx(0.96)
    well[4] = False
    assert practice._fastest(shares, seconds, well) < 0.94


def test_a_part_that_keeps_going_wrong_brings_down_the_braking_before_it():
    row = np.zeros(8, dtype=int)
    row[1] = 1
    assert np.flatnonzero(practice._to_blame(row)).tolist() == [0, 1]
    row[1] = practice.PATIENCE + 1
    assert np.flatnonzero(practice._to_blame(row)).tolist() == [0, 1, 7]
    assert not practice._to_blame(np.zeros(8, dtype=int)).any()


def test_practice_is_kept_on_disk_and_mended(tmp_path, monkeypatch):
    runs = []
    monkeypatch.setattr(practice.Practice, "run", lambda self: runs.append(1) or np.full(len(self.starts), 0.9))
    line, road = sharp_line("Spielberg", CAR), load_road("Spielberg", CAR)
    from f1sim.sim.expert import _along
    ask = lambda world=World(): practice.practised("Spielberg", CAR, line, _along(road, line, CAR)[::-1], None, world, tmp_path)
    assert np.allclose(ask(), 0.9) and np.allclose(ask(), 0.9) and len(runs) == 1
    next(tmp_path.iterdir()).write_text("{")
    ask()
    ask(World(ground=False))
    assert len(runs) == 3


def test_a_target_beyond_the_edge_comes_back_without_a_jump():
    held, places = Held(1), []
    for _ in range(40):
        places.append(3.0 + held.step(np.array([3.0]), np.array([-1.0]), np.array([1.0]), 0.05)[0, 0])
    assert np.abs(np.diff([3.0, *places])).max() <= BACK_MPS * 0.05 + 1e-9 and places[-1] == pytest.approx(1.0)


def test_two_cars_side_by_side_share_the_road():
    class Two:
        pass
    drivers, sim, race, paths, expert = Two(), Two(), Two(), Two(), Two()
    sim.n_cars, sim.s, sim.v, sim.lateral = 2, np.array([100.0, 101.0]), np.array([30.0, 30.0]), np.array([0.0, 2.2])
    sim.held = race.absent = np.zeros(2, dtype=bool)
    race.sim, race.running = sim, np.ones(2, dtype=bool)
    paths.length, paths.lateral = 5000.0, lambda path, s: np.full(np.shape(s), 0.0 if path == LINE else 2.2)
    expert.path, expert.aside = np.array([LINE, LEFT]), np.zeros((3, 2))
    drivers.race, drivers.paths, drivers.expert = race, paths, expert
    anywhere = np.full(2, -9.0), np.full(2, 9.0)
    move = beside(drivers, *anywhere)
    assert move[1] - move[0] == pytest.approx(SIDE_ROOM_M - 2.2) and move[0] < 0 < move[1]
    at_the_edge = beside(drivers, np.full(2, -9.0), np.array([9.0, 0.0]))   # the left one has no road left: the other makes all the room
    assert at_the_edge == pytest.approx([2.2 - SIDE_ROOM_M, 0.0])
    sim.s[1] = 120.0
    assert not beside(drivers, *anywhere).any()


def test_a_lower_margin_plans_slower_everywhere():
    fast, slow = plan_for("Spielberg", CAR), plan_for("Spielberg", CAR, 0.86)
    assert (slow.speed <= fast.speed + 1e-9).all() and slow.speed.min() < fast.speed.min()


@pytest.mark.parametrize("name", ["Shanghai", "Spa", "Monaco"])
def test_the_line_goes_round_the_tightest_corners_and_not_across_their_inside(name):
    from f1sim.sim.expert import _least_room, sharp_line
    from f1sim.sim.limit_plan import usable
    car = CARS["f1-2025-calibrated"]
    assert _least_room(usable(load_road(name, car), car).track, sharp_line(name, car)) > -0.5


def in_a_wake(sim, front, rear):
    sim.cond[:, COND["lift_front"]], sim.cond[:, COND["lift_rear"]] = front, rear


def test_behind_another_car_he_asks_for_less_of_the_brakes_and_in_clean_air_for_exactly_as_much():
    def pedal(front, rear):
        sim = BatchSim(["Spielberg"], 1, CAR)
        sim.place(0, s=0.0, speed=60.0)
        sim.force[0, [FORCE["load_front"], FORCE["load_rear"]]] = 11000.0, 10000.0
        in_a_wake(sim, front, rear)
        hands, one, v = ExpertDriver(sim).hands, np.ones(1), np.array([60.0])
        hands.look(v, np.array([0.003]), one)
        hands.steer(v, np.array([0.003]))
        assert (hands._held == 1.0).all() == (front == rear == 1.0)
        return hands.pedal(v, np.array([-60.0]), 0 * one, one, one, one)[0]

    clean, front, both = pedal(1.0, 1.0), pedal(0.85, 1.0), pedal(0.85, 0.80)
    assert clean < front < 0 and front <= both < 0


def test_he_brakes_into_a_bend_in_the_air_of_another_car_without_a_spin():
    """Melbourne, s 1050: he asked for the brakes of clean air, the front tyres had nothing left to turn with, and a rear
    wheel ran over the kerb onto the grass."""
    race = full_race("Melbourne", 1, 58, CORRECTED)
    drivers, sim, around = RaceDrivers(race, pace=np.ones(1), fast=True), race.sim, race._surround
    race._surround = lambda: (around(), in_a_wake(sim, 0.85, 0.90))
    worst = 0.0
    while race.distance[0] < sim.tracks[0].length + 1400 and race.t < 200 and worst < 30:
        race.step(drivers.act())
        worst = max(worst, abs(np.degrees(sim.force[0, FORCE["slip_rear"]])))
    assert worst < 12 and race.distance[0] > sim.tracks[0].length + 1300
