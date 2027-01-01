"""Who is to blame for a contact: the clear cases of the FIA's Driving Standards Guidelines of February 2026."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from f1sim.rl.blame import SHARED, Blame
from f1sim.rl.racing import CONTACT_COST, RacingEpisodes

ALL = ("weather", "controls", "flags", "aware")
DT = 0.05


@pytest.fixture(scope="module")
def field():
    return RacingEpisodes("Spielberg", 5, np.random.default_rng(0), extras=ALL, mix="race")


def place(field, kind):
    """(s, side of the inside of the corner) of a place on a straight, or at the apex of a slow corner."""
    corners, blame = field.aware.corners, field._blame
    if kind == "straight":
        s = next(s for s in np.arange(0, corners.length, 10.0) if corners.within[corners.at(np.array([s]))[0]] < 0 and corners.to_brake[corners.at(np.array([s]))[0]] > 300)
        return float(s), 1.0
    s = float(corners.slowest[np.argmin(corners.speed)])
    return s, float(blame._inside[np.searchsorted(blame._s, s, side="right") - 1])


def case(field, where, ahead, beside, moves, speeds=(50.0, 50.0), base=0.0):
    """Blame of car 0. Car 1 is `ahead` m further on and `beside` m nearer to the inside; `moves`: m/s of both towards the inside."""
    s, inside = place(field, where)
    lateral = base + np.array([[0.0, beside * inside]])
    before = lateral - np.array([moves]) * inside * DT
    return float(field._blame.of(np.array([ahead]), np.array([[s - ahead, s]]), lateral, before, np.array([speeds]), DT)[0])


@pytest.mark.parametrize("where", ["straight", "corner"])
def test_who_hits_another_from_behind_is_to_blame(field, where):
    assert case(field, where, 5.5, 0.2, (0, 0), (60, 50)) == 1


def test_who_moves_across_the_nose_of_a_car_behind_is_to_blame(field):
    assert case(field, "straight", 5.0, 1.5, (0, -3)) == 0


@pytest.mark.parametrize("speeds", [(50, 50), (53, 50), (50, 53)])
def test_on_a_straight_who_moves_over_is_to_blame_whoever_is_faster(field, speeds):
    assert case(field, "straight", 0.5, 1.9, (0, -2), speeds) == 0
    assert case(field, "straight", 0.5, 1.9, (2, 0), speeds) == 1
    assert case(field, "straight", 0.5, 1.9, (1, -1), speeds) == SHARED


def test_on_the_inside_a_car_beside_the_mirror_has_a_right_to_room(field):
    # car 0 is on the inside, car 1 outside of it turns in
    assert case(field, "corner", 1.0, -1.9, (0, 2)) == 0
    assert case(field, "corner", 3.0, -1.9, (0, 2)) == 1, "only its nose is beside the rear wheel"
    assert case(field, "corner", 1.0, -1.9, (0, 2), (60, 50)) == 1, "it dived in"


def test_on_the_outside_only_a_car_that_is_ahead_has_a_right_to_room(field):
    # car 0 is on the outside and behind; the inside one runs wide onto it
    assert case(field, "corner", 1.0, 1.9, (0, -2)) == 1
    assert case(field, "corner", 0.1, 1.9, (0, -2)) == 0
    assert case(field, "corner", -1.0, 1.9, (0, -2)) == 0, "it is ahead"


def test_who_is_named_first_makes_no_difference(field):
    rng, s0 = np.random.default_rng(1), field.sim.tracks[0].length
    n = 500
    ahead = rng.uniform(-6, 6, n)
    s = rng.uniform(0, s0, n)
    s = np.column_stack([s, s + ahead])
    lateral, v = rng.uniform(-3, 3, (n, 2)), rng.uniform(20, 80, (n, 2))
    before = lateral - rng.normal(0, 2, (n, 2)) * DT
    first = field._blame.of(ahead, s, lateral, before, v, DT)
    other = field._blame.of(-ahead, s[:, ::-1], lateral[:, ::-1], before[:, ::-1], v[:, ::-1], DT)
    assert first + other == pytest.approx(np.ones(n)) and set(first) <= {0.0, SHARED, 1.0}


def test_the_blame_stays_while_two_cars_touch_and_sets_the_price(field):
    f = field
    f.begin()
    f.present[:] = True
    s, _ = place(f, "straight")
    for c, (along, side, v) in enumerate(((0, 0.0, 55.0), (5.5, 0.0, 45.0), (300, 0, 40.0), (400, 0, 40.0), (500, 0, 40.0))):
        f.sim.place(c, s + along, side, v)
    touched = f._touch(f.sim.lateral.copy())[1]
    assert touched[:2].tolist() == [1, 0]
    f.sim.place(0, s, 0.0, 45.0), f.sim.place(1, s + 5.5, 0.0, 45.5)
    share = f._to_blame(np.array([1, 1, 0, 0, 0], dtype=bool), f.sim.lateral + [0, 1, 0, 0, 0])
    assert share[0, 0, 1] == 1 and share[0, 1, 0] == 0
    assert (f._to_blame(np.zeros(5, dtype=bool), f.sim.lateral) == 0).all() and CONTACT_COST > 0
