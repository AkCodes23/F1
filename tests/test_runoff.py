"""Run-off: what lies beside the road (track/runoff.py), what the wheels feel of it and barriers (sim/runoff.py)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.car.dynamic import GRAVITY
from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import Damage
from f1sim.sim.dynamics import COND
from f1sim.sim.full import all_effects
from f1sim.sim.runoff import WALL_HARD, RunOff, into_barriers
from f1sim.sim.wheels import Wheels
from f1sim.track import catalog
from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2
from f1sim.track.road import GRASS_GRIP, KERB_GRIP, load_road
from f1sim.track.kerbs import load_kerbs
from f1sim.track.runoff import DATA_DIR, LEFT, NAMES, RIGHT, SINK_MPS, SURFACES, Surface, load_runoff

CAR = "f1-2025-calibrated"
MU = (CARS[CAR].mu_front + CARS[CAR].mu_rear) / 2


def simulation(track="Monza", cars=1, effects=None):
    sim = BatchSim([track], cars, CAR, effects=[RunOff()] if effects is None else effects)
    sim.free_drive = True
    return sim


def spot(track, surface, side=LEFT, deep=4.0):
    """(s, m beyond the edge) of a straight piece without kerb where this surface follows the 1 m verge and reaches at least `deep`."""
    road = load_road(track, CARS[CAR])
    beside = load_runoff(road.track)
    wide = np.minimum(beside.until[:, side, 1], beside.barrier[:, side])
    good = (beside.until[:, side, 0] == 1.0) & (beside.surface[:, side, 1] == NAMES.index(surface)) & (wide > deep + 1) & ~road.kerb
    good &= load_kerbs(road.track).kind[:, side] == 0
    run = good & np.roll(good, 3) & np.roll(good, -3)
    return float(road.track.s[np.flatnonzero(run)[0]]) + 0.1


def put(sim, s, beyond, side=LEFT, speed=20.0, turned=0.0, c=0):
    right, left = sim.tracks[0].widths_at(s)
    sim.place(c, s, left + beyond if side == LEFT else -right - beyond, speed, turned)


@pytest.mark.parametrize("name", list(CIRCUITS))
def test_every_current_circuit_has_believable_surroundings(name):
    track = load_road(name, CARS[CAR]).track
    beside = load_runoff(track)
    assert beside.surface.shape[:2] == (len(track.s), 2)
    assert (beside.barrier >= 1.0).all() and (beside.barrier <= 60).all()
    assert (beside.barrier >= 1.5).mean() > 0.98  # only a published one stands nearer
    finite = np.isfinite(beside.until[:, :, 1:])
    assert (beside.until[:, :, 1:][finite] > beside.until[:, :, :-1][finite]).all()


def test_another_layout_of_the_same_circuit_gets_no_surroundings():
    assert load_runoff(catalog.load_track("YasMarina")) is None
    with pytest.raises(ValueError):
        RunOff().bind(SimpleNamespace(tracks=[catalog.load_track("YasMarina")]))


def test_monza_has_its_mapped_gravel_outside_the_parabolica():
    track = load_road("Monza", CARS[CAR]).track
    beside, here = load_runoff(track), (track.s > 5180) & (track.s < 5400)
    gravel = (beside.surface == NAMES.index("gravel")).any(axis=2)
    assert gravel[here, LEFT].mean() > 0.8 and beside.surface_mapped[here, LEFT].mean() > 0.8


@pytest.mark.parametrize("bad", [dict(friction=0.0), dict(share=1.5), dict(rolling=-0.1), dict(rolling=np.nan)])
def test_impossible_surfaces_are_refused(bad):
    with pytest.raises(ValueError):
        Surface(**(dict(friction=0.5, share=1.0, rolling=0.1) | bad))


def test_each_wheel_feels_the_ground_below_it():
    sim, half = simulation("Monza"), CARS[CAR].track_width / 2
    grass, verge = SURFACES["grass"].friction / MU, SURFACES["asphalt"].share
    for beyond, left, right in ((0.0, verge, 1.0), (1.0, grass, verge), (1.1 + half, grass, grass)):
        put(sim, spot("Monza", "grass"), beyond)
        sim._conditions(np.zeros((1, 2)))
        np.testing.assert_allclose(sim.runoff.grip[0], [left, right, left, right])
        assert sim.surface[0] == pytest.approx((left + right) / 2)


def test_a_turned_car_has_its_front_wheels_on_other_ground_than_its_rear_wheels():
    sim = simulation("Monza")
    put(sim, spot("Monza", "grass"), 0.9, turned=0.8)
    felt = sim._conditions(np.zeros((1, 2)))
    assert (sim.runoff.grip[0, :2] < 0.22).all()   # friction 0.37 of grass [R] over 1.7 to 1.8 of these tyres [R]
    assert (sim.runoff.grip[0, 2:] >= 0.95).all()
    assert felt[0, COND["grip_front"]] < 0.3 and felt[0, COND["grip_rear"]] >= 0.95


def test_with_the_wheels_effect_the_ground_counts_once_and_by_load():
    grips = []
    for effects in ([RunOff()], [Wheels(), RunOff()]):
        sim = simulation("Monza", effects=effects)
        put(sim, spot("Monza", "grass"), 1.0)
        sim.force[0, :2] = 8000.0
        grips.append(sim._conditions(np.zeros((1, 2)))[0, :2])
    np.testing.assert_allclose(*grips)  # driving straight on, all wheels carry the same


def test_the_kerb_comes_before_the_ground_behind_it():
    sim, road = simulation("Monza"), load_road("Monza", CARS[CAR])
    here = load_kerbs(road.track).size[:, LEFT] == 1
    s = road.track.s[np.flatnonzero(here)[0]] + 0.1
    put(sim, s, -0.3, speed=0.0)
    sim._conditions(np.zeros((1, 2)))
    assert sim.runoff.grip[0, 0] == KERB_GRIP and sim.runoff.grip[0, 1] == 1


@pytest.mark.parametrize("track, surface, expected", [
    ("Silverstone", "gravel", SURFACES["gravel"].rolling + (SURFACES["gravel"].at_rest - SURFACES["gravel"].rolling) * np.exp(-15 / SINK_MPS)),
    ("Monza", "grass", 0.05)])
def test_soft_ground_slows_a_rolling_car_by_its_resistance(track, surface, expected):
    s, loss = spot(track, surface), []
    for effects in ([RunOff()], []):
        sim = simulation(track, effects=effects)
        put(sim, s, 2.5, speed=15.0)
        sim.step(np.zeros((1, 2)))
        loss.append(15.0 - sim.v[0])
    assert loss[0] - loss[1] == pytest.approx(expected * GRAVITY * sim.dt, rel=0.1)


def test_a_car_comes_to_rest_in_gravel_and_is_not_pushed_back():
    sim = simulation("Silverstone")
    put(sim, spot("Silverstone", "gravel"), 2.5, speed=6.0)
    for _ in range(120):
        sim.step(np.zeros((1, 2)))
        assert sim.v[0] >= 0
    assert sim.v[0] < 1.0


def test_only_the_corrected_car_meets_the_real_surroundings():
    has = lambda corrected: any(isinstance(e, RunOff) for e in all_effects(corrected=corrected))
    assert has(True) and not has(False)
    sim = BatchSim(["Monza"], 1, "f1-2025")
    put(sim, spot("Monza", "grass"), 3.0, speed=0.0)
    sim._conditions(np.zeros((1, 2)))
    assert sim.runoff is None and sim.surface[0] == GRASS_GRIP


# -------------------------------------------------------------------- barriers

def test_without_surroundings_the_old_rule_holds():
    sim = BatchSim(["Monza"], 4, "f1-2025")
    for c, beyond in enumerate((11.9, 12.1, 12.1, -3.0)):
        put(sim, 300.0, beyond, c=c)
    sim.held[2] = True
    before = sim.v.copy()
    assert into_barriers(sim, 12.0).tolist() == [False, True, False, False]
    np.testing.assert_array_equal(sim.v, before)


def at_the_wall(speed, turned, side=LEFT, effects=None):
    sim = simulation("Monza", effects=effects)
    s = spot("Monza", "grass", side)
    barrier = sim.runoff.barrier[0, np.searchsorted(sim.tracks[0].s, s) - 1, 0 if side == LEFT else 1]
    put(sim, s, barrier - 0.5, side, speed, turned if side == LEFT else -turned)
    return sim, barrier


def outward(sim, side=LEFT):
    angle = sim.heading[0] - sim._theta[0, sim.near[0]]
    return (1 if side == LEFT else -1) * (sim.v[0] * np.sin(angle) + sim.vy[0] * np.cos(angle))


@pytest.mark.parametrize("side", [LEFT, RIGHT])
def test_a_barrier_stops_a_car_that_slides_along_it_but_does_not_end_its_race(side):
    sim, barrier = at_the_wall(40.0, 0.1, side)
    assert not into_barriers(sim, 12.0)[0]
    beyond = lambda: max(sim.lateral[0] - sim.left[0], -sim.lateral[0] - sim.right[0])
    assert outward(sim, side) < 4.0 and beyond() < barrier - 0.9
    turn = sim.yaw_rate[0] if side == LEFT else -sim.yaw_rate[0]
    assert turn < 0  # the nose is pushed away from the barrier
    for _ in range(25):
        sim.step(np.zeros((1, 2)))
        assert not into_barriers(sim, 12.0)[0]
    assert outward(sim, side) < 0.5 and beyond() < barrier - 0.9 and 25 < sim.v[0] < 40


def test_closing_speed_decides_whether_the_car_is_out():
    for speed, out in ((0.8 * WALL_HARD, False), (1.3 * WALL_HARD, True)):
        sim, _ = at_the_wall(speed, np.pi / 2)
        assert bool(into_barriers(sim, 12.0)[0]) is out
        assert np.hypot(sim.v[0], sim.vy[0]) < 0.5


def test_a_hit_breaks_the_nose_and_a_car_in_the_pit_lane_meets_no_barrier():
    damage = Damage()
    sim, _ = at_the_wall(10.0, 1.2, effects=[damage, RunOff()])
    sim.held[0] = True
    assert not into_barriers(sim, 12.0)[0] and sim.v[0] == 10.0 and damage.nose[0] == 0
    sim.held[0] = False
    into_barriers(sim, 12.0)
    assert damage.nose[0] > 0.3 and damage.floor[0] == 0


def test_a_car_on_the_road_meets_no_barrier_anywhere():
    for name in CIRCUITS:
        sim = simulation(name, cars=60)
        for c in range(60):
            put(sim, sim.tracks[0].length * c / 60, -1.1, c % 2, 30.0, c=c)
        x = sim.x.copy()
        assert not into_barriers(sim, 12.0).any(), name
        np.testing.assert_array_equal(sim.x, x)


@pytest.mark.parametrize("name, s, side", [("Sakhir", 2729, LEFT), ("Austin", 669, LEFT), ("Shanghai", 4801, RIGHT)])
def test_a_car_that_turns_in_to_the_apex_of_a_hairpin_meets_no_barrier(name, s, side):
    """The centre of so tight a bend lies just beside the road. It is where the rays of the data meet, and not a wall."""
    sim = simulation(name)
    put(sim, s, -0.5, side, 22.0, 0.42 if side == LEFT else -0.42)
    v = sim.v.copy()
    assert not into_barriers(sim, 12.0)[0]
    np.testing.assert_array_equal(sim.v, v)


@pytest.mark.parametrize("name", list(CIRCUITS))
def test_the_white_line_is_not_the_edge_of_the_asphalt(name):
    """A wheel a hand's breadth over the line is not on grass: the road's width is not known that well."""
    track = load_road(name, CARS[CAR]).track
    beside = load_runoff(track)
    assert (beside.surface[:, :, 0] == NAMES.index("asphalt")).all() and (beside.until[:, :, 0] >= 0.5).all()


def test_a_car_nosed_into_a_barrier_is_turned_along_it_and_can_drive_off():
    sim, barrier = at_the_wall(12.0, 0.7)
    for _ in range(100):
        sim.step(np.array([[0.0, 0.3]]))
        assert not into_barriers(sim, 12.0)[0]
        assert sim.lateral[0] - sim.left[0] < barrier - 0.7
    angle = sim.heading[0] - sim._theta[0, sim.near[0]]
    assert abs(angle) < 0.25 and sim.v[0] > 5.0


def test_a_barrier_never_adds_energy():
    car = CARS[CAR]
    for speed, turned in ((30.0, 0.2), (12.0, 0.7), (10.0, 1.5), (10.0, 2.4)):
        sim, _ = at_the_wall(speed, turned)
        into_barriers(sim, 12.0)
        after = car.mass * (sim.v[0] ** 2 + sim.vy[0] ** 2) + car.yaw_inertia * sim.yaw_rate[0] ** 2
        assert after <= car.mass * speed**2


@pytest.mark.parametrize("name", ("Shanghai", "MexicoCity", "SaoPaulo", "Imola", "Lusail", "Miami", "LasVegas", "Zandvoort"))
def test_the_surroundings_of_the_later_circuits_are_whole(name):
    track = load_track_v2(name)[0]
    beside = load_runoff(track)
    assert beside.barrier.shape == (len(track.s), 2) and (beside.barrier >= 1.0).all() and (beside.barrier <= 60).all()
    assert (beside.surface[:, :, 0] == NAMES.index("asphalt")).all() and (beside.until[:, :, 0] >= 0.5).all()


@pytest.mark.parametrize("name, start, end, side", [("Budapest", 1986, 2166, LEFT), ("Melbourne", 1862, 1927, LEFT),
                                                    ("Spielberg", 2640, 2820, RIGHT), ("Catalunya", 793, 883, LEFT)])
def test_published_gravel_lies_outside_its_corner(name, start, end, side):
    """Turn 5, turn 6, turn 6 and turn 1: see track/facts.py."""
    track = load_road(name, CARS[CAR]).track
    here = (track.s > start) & (track.s < end)
    assert (np.sign(track.curvature[here].mean()) < 0) == (side == LEFT)  # a right-hander has its outside on the left
    assert (load_runoff(track).surface[here, side] == NAMES.index("gravel")).any(axis=1).mean() > 0.9


# ------------------------------------------------------- published barriers (data/runoff/walls.json)

@pytest.mark.parametrize("name, start, end, side, metres", [
    ("Singapore", 605, 685, RIGHT, 1.0), ("Montreal", 440, 680, LEFT, 1.8), ("Montreal", 1440, 1980, LEFT, 1.8),
    ("Melbourne", 335, 445, LEFT, 60.0), ("Jeddah", 2600, 2730, RIGHT, 9.0), ("Shanghai", 480, 690, LEFT, 60.0)])
def test_a_published_barrier_stands_where_it_was_published(name, start, end, side, metres):
    track = load_track_v2(name)[0]
    here = (track.s > start) & (track.s < end)
    away = load_runoff(track).barrier[here, side]
    assert np.median(away) == pytest.approx(metres, abs=0.05) and (away <= metres).all()


@pytest.mark.parametrize("name", (*CIRCUITS, *WAITING))
def test_barriers_stand_on_both_sides_and_say_where_they_come_from(name):
    rows = [r.split(",") for r in (DATA_DIR / f"{name}.csv").read_text().splitlines() if r[0] != "#"]
    assert {r[-1] for r in rows} <= {"osm", "bridged", "published", "derived", "estimate"}
    for side in ("1", "-1"):
        assert all(1.0 <= float(r[-3]) <= 60 for r in rows if r[1] == side)


def test_a_mapped_barrier_stays_where_it_is_when_the_road_becomes_wider():
    track = load_track_v2("Spa")[0]
    wider = replace(track, w_left=track.w_left + 1.0, w_right=track.w_right)
    before, after = load_runoff(track), load_runoff(wider)
    far = before.barrier_mapped[:, LEFT] & (before.barrier[:, LEFT] > 3)
    np.testing.assert_allclose(after.barrier[far, LEFT], before.barrier[far, LEFT] - 1.0, atol=0.02)
    np.testing.assert_array_equal(after.barrier[~before.barrier_mapped[:, LEFT], LEFT], before.barrier[~before.barrier_mapped[:, LEFT], LEFT])
    np.testing.assert_allclose(after.barrier[:, RIGHT], before.barrier[:, RIGHT], atol=0.02)
    finite = np.isfinite(after.until[:, :, 1:])
    assert (after.until[:, :, 1:][finite] > after.until[:, :, :-1][finite]).all()
