"""Where a slide costs downforce, the rule driver steers against it, makes up for cold brakes and leaves the pits gently."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED
from f1sim.race.drivers import RaceDrivers
from f1sim.race.easing import BACK_MPS, EDGE_ROOM_M, keep_on_road
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE, RIGHT, STEP_M
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import FORCE
from f1sim.sim.expert import MOST_FRONT, ExpertDriver
from f1sim.track.kerbs import kerb_types, load_kerbs
from f1sim.track.runoff import NAMES, load_runoff


def driver_at(rear_deg=0.0, front_deg=0.0, guarded=True):
    sim = BatchSim(["Monza"], 1, "f1-2025")
    sim.place(0, s=0.0, speed=55.0)
    sim.force[0, FORCE["slip_rear"]], sim.force[0, FORCE["slip_front"]] = np.radians([rear_deg, front_deg])
    driver = ExpertDriver(sim)
    driver.releases_brakes = guarded
    return driver


def steering(rear_deg, front_deg, guarded=True, bend=0.012):
    return driver_at(rear_deg, front_deg, guarded)._steer(np.array([55.0]), np.array([bend]))[0]


def braking(share, want=-16.0):
    driver = driver_at()
    driver.brakes = np.array([share])
    return driver._pedal(np.array([55.0]), np.array([want]), np.zeros(1), np.zeros(1))[0]


def test_it_steers_as_usual_while_the_tyres_grip():
    assert steering(-4.0, -4.5) == steering(-4.0, -4.5, guarded=False)


def test_it_turns_the_wheel_back_the_more_the_rear_slides():
    """In a bend to the left both slips are negative."""
    back = [steering(rear, -5.5, guarded=False) - steering(rear, -5.5) for rear in (-5.0, -7.0, -9.0)]
    assert back[0] == 0 and 0 < back[1] < back[2]


def test_it_does_the_same_to_both_sides():
    assert steering(8.0, 5.5, bend=-0.012) == pytest.approx(-steering(-8.0, -5.5))


def test_it_does_not_push_the_front_tyres_past_their_peak():
    assert steering(0.0, -12.0, guarded=False) > steering(0.0, -12.0)
    assert steering(0.0, -12.0) == pytest.approx(np.radians(-12.0) + MOST_FRONT)


def test_it_presses_harder_when_the_discs_are_cold():
    assert braking(0.5) == pytest.approx(2 * braking(1.0)) and braking(1.0) < 0


def test_only_the_corrected_car_has_its_brakes_judged():
    for car, judged in ((CORRECTED, True), ("f1-2025", False)):
        race = full_race("Spielberg", 2, 2, car)
        drivers = RaceDrivers(race)
        race.sim.condition.outputs.brake_rear[:] = 0.5
        drivers.act()
        assert (drivers.expert.brakes < 0.9).all() == judged


def leaving_the_pits(car):
    """(drivers, race) at the step on which car 0 is back on the road, 4 m beside the line."""
    race = full_race("Spielberg", 2, 2, car)
    drivers = RaceDrivers(race)
    drivers.expert.path[:] = LINE
    drivers._wanted = lambda c, others, ahead: LINE
    race.pits.inside[0] = True
    drivers.act()
    race.pits.inside[0] = False
    s = 600.0
    race.sim.place(0, s=s, lateral=float(drivers.paths.lateral(LINE, s)) + 4.0, speed=45.0)
    return drivers, race


@pytest.mark.parametrize("car, gentle", [(CORRECTED, True), ("f1-2025", False)])
def test_out_of_the_pits_it_moves_over_to_its_line_gradually(car, gentle):
    drivers, _ = leaving_the_pits(car)
    drivers.act()
    assert (drivers.expert.throttle[0] < 1) == gentle
    assert (abs(drivers.expert.aside[0, 0]) > 1) == gentle
    assert drivers.expert.throttle[1] == 1


def test_on_the_way_over_it_comes_back_to_the_road_without_a_jump():
    """The driver of the corrected car is not cut off at the edge at once any more: that moved the target 1.3 m in 0.2 s and spun
    the car (race/easing.py, Held)."""
    drivers, race = leaving_the_pits(CORRECTED)
    sim, speed = race.sim, np.full(2, 45.0)
    sim.held[:] = False
    path = drivers.paths.lateral(drivers.expert.path, sim.s)
    for side in (-1, 1):
        beyond = np.where(side > 0, sim.left, -sim.right) - path + 1.5 * side
        drivers._held.forget(np.ones(2, dtype=bool))
        before = beyond
        for _ in range(60):
            drivers.expert.aside = np.array([beyond, np.zeros(2), np.zeros(2)])
            drivers._keep_on_road(speed)
            assert (np.abs(drivers.expert.aside[0] - before) <= BACK_MPS * sim.dt + 1e-9).all()
            before = drivers.expert.aside[0].copy()
        place = path + before
        assert (place <= sim.left).all() and (place >= -sim.right).all()


def beside(place, kerb=False, n=500):
    """What keep_on_road says on a round road, 5 m wide to each side, for a path at `place` from station 240 to 260."""
    path = np.zeros(n)
    path[240:260] = place
    return keep_on_road(path, np.full(n, 5.0), np.full(n, 5.0), np.full(n, kerb), 2.0)


@pytest.mark.parametrize("side", [1, -1])
def test_a_line_along_an_edge_without_kerb_is_moved_away_from_it(side):
    shift = beside(side * 4.3)[0]
    assert shift[240:260] == pytest.approx(np.full(20, side * (5.0 - EDGE_ROOM_M - 4.3)))
    assert (shift[:190] == 0).all() and (shift[310:] == 0).all()


def test_a_wheel_may_run_on_a_kerb():
    assert (beside(4.3, kerb=True) == 0).all()


def test_it_moves_over_gently_and_says_how_fast():
    shift, slope, bend = beside(4.3)
    assert np.abs(bend).max() * 60.0**2 < 5.0  # m/s^2 at 216 km/h, of some 35
    assert np.cumsum(slope) * 2.0 == pytest.approx(shift, abs=0.02)


@pytest.mark.parametrize("name", ["Suzuka", "Monza"])
def test_every_path_keeps_its_wheels_off_the_grass(name):
    """Kerbs and asphalt beside the road may be used since the driver of 2026-12-23, with the car's middle inside the white line."""
    drivers = RaceDrivers(full_race(name, 2, 2, CORRECTED))
    sim, at = drivers.race.sim, np.arange(0.0, drivers.paths.length, STEP_M)
    track, half = sim.tracks[0], 0.5 * sim.car.track_width
    near = np.round(at / track.length * len(track.s)).astype(int) % len(track.s)
    ground, kerbs = load_runoff(track), kerb_types().width[load_kerbs(track).kind][near]
    widths = [np.interp(at, track.s, w, period=track.length) for w in (track.w_left, track.w_right)]
    for path in (LINE, LEFT, RIGHT):
        place = drivers.paths.lateral(path, at) + drivers._shift[0, path]
        for side, room in enumerate((widths[0] - place, widths[1] + place)):
            over = half - room           # m from the line to the middle of the wheel beyond it
            band = (ground.until[near, side] < np.maximum(over, 0.0)[:, None]).sum(axis=1)
            soft = ground.surface[near, side, np.minimum(band, ground.surface.shape[2] - 1)] != NAMES.index("asphalt")
            assert room.min() > 0.05 and not (soft & (over > np.maximum(kerbs[:, side], 0.0))).any()
