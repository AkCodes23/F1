"""Racing building blocks: contact, wake, order and neighbours. Grid and pit lane: test_race_places.py."""
import time

import numpy as np
import pytest

from f1sim.race import contact, neighbours, order, wake
from f1sim.track.catalog import load_track

LENGTH, WIDTH = 5.6, 2.0
MASS, INERTIA = 800.0, 1200.0


# ---------------------------------------------------------------- contact

def run_contact(x, y, heading, vx, vy, yaw_rate, race=None, active=None, mass=None, **kw):
    n = len(x)
    full = lambda v: np.full(n, float(v))
    return contact.resolve_contacts(
        np.array(x, float), np.array(y, float), np.array(heading, float), np.array(vx, float),
        np.array(vy, float), np.array(yaw_rate, float), full(MASS) if mass is None else np.array(mass, float),
        full(INERTIA), full(LENGTH), full(WIDTH),
        np.zeros(n, int) if race is None else np.array(race),
        np.ones(n, bool) if active is None else np.array(active), **kw)


def momentum(x, y, h, vx, vy, w, mass):
    wx, wy = vx * np.cos(h) - vy * np.sin(h), vx * np.sin(h) + vy * np.cos(h)
    energy = 0.5 * (mass * (wx ** 2 + wy ** 2) + INERTIA * w ** 2).sum()
    return np.array([(mass * wx).sum(), (mass * wy).sum(),
                     (mass * (x * wy - y * wx) + INERTIA * w).sum()]), energy


def test_rear_end_hit_is_symmetric():
    hit = run_contact([0, 5.0], [0, 0], [0, 0], [60, 50], [0, 0], [0, 0], restitution=0.2, friction=0.5)
    np.testing.assert_allclose(hit.vx, [54, 56])
    np.testing.assert_allclose([hit.vy, hit.yaw_rate], 0, atol=1e-9)
    np.testing.assert_allclose(hit.severity, 10)
    assert hit.x[1] - hit.x[0] >= LENGTH
    assert hit.x.sum() == pytest.approx(5.0)


def test_fast_rear_end_hit_is_not_mistaken_for_a_side_hit():
    """At 50 m/s closing the cars overlap by more than a car width within one step."""
    hit = run_contact([0, 3.2], [0, 0.3], [0, 0], [80, 30], [0, 0], [0, 0])
    assert hit.severity[0] == pytest.approx(50)
    assert hit.vx[0] < 60 and hit.x[1] - hit.x[0] >= LENGTH


def test_glancing_side_hit_mostly_keeps_speed():
    hit = run_contact([0, 1.0], [0, 1.9], [0, 0], [70, 68], [1, -1], [0, 0])
    np.testing.assert_allclose(hit.severity, 2.0)
    assert (np.abs(hit.vx - [70, 68]) < 2).all()
    assert hit.vy[0] < 1 and hit.vy[1] > -1
    assert (hit.vy[1] + 0.5 * -hit.yaw_rate[1]) > (hit.vy[0] + 0.5 * hit.yaw_rate[0])  # parting where they touched
    assert hit.y[1] - hit.y[0] >= WIDTH - 1e-9


def test_off_centre_hit_spins_the_cars():
    hit = run_contact([0, 5.0], [0, 1.5], [0, 0], [60, 40], [0, 0], [0, 0], friction=0.0)
    assert hit.yaw_rate[0] > 0.1 and hit.yaw_rate[1] > 0.1  # struck left of A's centre, right of B's


def test_mirrored_hit_gives_mirrored_result():
    a = run_contact([0, 4.5], [0, 1.2], [0.1, -0.2], [60, 40], [0, 1], [0.1, 0])
    b = run_contact([0, 4.5], [0, -1.2], [-0.1, 0.2], [60, 40], [0, -1], [-0.1, 0])
    np.testing.assert_allclose(a.vx, b.vx)
    np.testing.assert_allclose(a.vy, -b.vy)
    np.testing.assert_allclose(a.yaw_rate, -b.yaw_rate)


def test_momentum_is_conserved_and_energy_never_grows():
    rng = np.random.default_rng(1)
    touched = 0
    for _ in range(300):
        n = rng.integers(2, 7)
        x, y, h = rng.uniform(-4, 4, n), rng.uniform(-4, 4, n), rng.uniform(-np.pi, np.pi, n)
        vx, vy, w = rng.uniform(-20, 80, n), rng.uniform(-5, 5, n), rng.uniform(-2, 2, n)
        mass = rng.uniform(700, 900, n)
        hit = run_contact(x, y, h, vx, vy, w, mass=mass)
        before, energy = momentum(x, y, h, vx, vy, w, mass)
        # Angular momentum is conserved by the impulses, so compare at the old positions (one pass).
        after, energy_after = momentum(x, y, h, hit.vx, hit.vy, hit.yaw_rate, mass)
        np.testing.assert_allclose(after[:2], before[:2], atol=1e-6)
        assert energy_after <= energy * (1 + 1e-9)
        np.testing.assert_allclose([(mass * hit.x).sum(), (mass * hit.y).sum()],
                                   [(mass * x).sum(), (mass * y).sum()], atol=1e-6)
        if n == 2:
            np.testing.assert_allclose(after[2], before[2], atol=1e-5)
        touched += (hit.severity > 0).any()
    assert touched > 150


def test_cars_are_separated_after_a_pile_up():
    hit = run_contact([0, 5.0, 10.0], [0, 0.2, -0.2], [0, 0, 0], [50, 30, 10], [0] * 3, [0] * 3)
    again = run_contact(hit.x, hit.y, [0, 0, 0], hit.vx, hit.vy, hit.yaw_rate)
    np.testing.assert_allclose(again.x, hit.x, atol=0.05)


def test_contact_ignores_other_races_inactive_cars_and_separating_cars():
    state = ([0, 5.0], [0, 0], [0, 0], [60, 50], [0, 0], [0, 0])
    for kw in ({"race": [0, 1]}, {"active": [True, False]}):
        hit = run_contact(*state, **kw)
        np.testing.assert_array_equal(hit.x, state[0])
        np.testing.assert_array_equal(hit.vx, state[3])
        np.testing.assert_array_equal(hit.severity, 0)
    apart = run_contact([0, 5.0], [0, 0], [0, 0], [50, 60], [0, 0], [0, 0])
    np.testing.assert_array_equal(apart.vx, [50, 60])
    np.testing.assert_array_equal(apart.severity, 0)


def test_touching_is_exact_for_rotated_cars():
    """Bounding circles overlap but the rectangles do not."""
    hit = run_contact([0, 0], [0, 2.1], [0, 0], [60, 50], [5, -5], [0, 0])
    np.testing.assert_array_equal(hit.severity, 0)
    hit = run_contact([0, 0], [0, 2.1], [0, 0.3], [0, 0], [5, -5], [0, 0])
    assert (hit.severity > 0).all()


def test_contact_does_not_change_its_inputs():
    x = np.array([0, 5.0])
    v = np.array([60.0, 50.0])
    z, one = np.zeros(2), np.ones(2)
    contact.resolve_contacts(x, z, z, v, z, z, MASS * one, INERTIA * one, LENGTH * one, WIDTH * one,
                             np.zeros(2, int), np.ones(2, bool))
    np.testing.assert_array_equal(x, [0, 5.0])
    np.testing.assert_array_equal(v, [60, 50])


def suzuka_crossover():
    """Arc lengths of the two roads where the circuit passes over itself."""
    t = load_track("Suzuka")
    d = np.hypot(*(t.centre[:, None] - t.centre[None]).transpose(2, 0, 1))
    gap = np.abs((t.s[:, None] - t.s[None] + t.length / 2) % t.length - t.length / 2)
    i, j = np.unravel_index(np.argmin(np.where(gap > 500, d, 1e9)), d.shape)
    return t, t.s[i], t.s[j]


def test_suzuka_bridge_does_not_couple_the_two_roads():
    t, a, b = suzuka_crossover()
    (xa, ya, ha), (xb, yb, hb) = t.pose_at(a), t.pose_at(b)
    x, y, h = np.array([xa, xb]), np.array([ya, yb]), np.array([ha, hb])
    v, z = np.full(2, 60.0), np.zeros(2)
    s, length = np.array([a, b]), np.full(2, t.length)
    assert (run_contact(x, y, h, v, z, z).severity > 0).any()  # without s the levels would collide
    assert (run_contact(x, y, h, v, z, z, s=s, lap_length=length).severity == 0).all()
    race, active = np.zeros(2, int), np.ones(2, bool)
    drag, down = wake.wake_effect(s, z, race, active, length)
    np.testing.assert_array_equal([drag, down], 1.0)
    seen = neighbours.nearest_cars(x, y, h, v, z, s, race, active, length, k=2)
    np.testing.assert_array_equal(seen, 0)


# ---------------------------------------------------------------- wake

def wake_pair(gap, side=0.0, params=wake.DEFAULT, **kw):
    s = np.array([100.0, 100.0 + gap])
    drag, down = wake.wake_effect(s % 5000, np.array([0.0, side]), kw.get("race", np.zeros(2, int)),
                                  kw.get("active", np.ones(2, bool)), np.full(2, 5000.0), params)
    return drag, down


@pytest.mark.parametrize("name", sorted(wake.ERAS))
def test_wake_matches_the_published_points(name):
    p = wake.ERAS[name]
    for gap, loss in ((10.0, p.downforce_loss_10m), (20.0, p.downforce_loss_20m)):
        drag, down = wake_pair(gap, params=p)
        assert down[0] == pytest.approx(1 - loss, abs=1e-6)
        assert drag[0] < 1 and drag[1] == down[1] == 1.0


def test_wake_is_smooth_bounded_and_fades():
    gaps = np.arange(-20, 250, 0.1)
    both = np.array([[m[0] for m in wake_pair(g)] for g in gaps])
    assert (both > 0.5).all() and (both <= 1).all()
    assert np.abs(np.diff(both, axis=0)).max() < 0.02
    assert (both[gaps <= 0] == 1).all() and (both[gaps > 200] == 1).all()
    behind = gaps > 6
    assert (np.diff(both[behind], axis=0) >= -1e-12).all()


def test_the_long_tow_reaches_a_car_two_seconds_behind_and_keeps_the_published_dirty_air():
    p, length = wake.ERAS["2025"], np.full(2, 5000.0)

    def air(gap, side=0.0):
        s = np.array([100.0, 100.0 + gap]) % 5000
        drag, down = wake.wake_effect(s, np.array([0.0, side]), np.zeros(2, int), np.ones(2, bool), length, p, tow=wake.TOW)
        assert drag[1] == down[1] == 1.0 or gap <= 0
        return drag[0], down[0]

    assert air(10.0)[1] == pytest.approx(1 - p.downforce_loss_10m) and air(20.0)[1] == pytest.approx(1 - p.downforce_loss_20m)
    assert 0.09 < 1 - air(10.0)[0] < 0.12 and 0.015 < 1 - air(160.0)[0] < 0.03   # 160 m: two seconds at 290 km/h
    assert wake_pair(160.0, params=p)[0][0] == 1.0                               # without it there is nothing left there
    both = np.array([air(g) for g in np.arange(6.0, 480.0, 0.5)])
    assert (np.diff(both, axis=0) >= -1e-12).all() and (both[-20:] == 1).all()
    assert (both[both[:, 0] < 1][:, 1] <= both[both[:, 0] < 1][:, 0] + 1e-12).all()  # slower air never costs less downforce than drag
    assert air(-5.0) == (1.0, 1.0) and air(160.0, side=40.0)[0] > 0.999


def test_only_the_strongest_wake_counts_with_the_long_tow_too():
    s, rng = np.array([0.0, 30.0, 90.0, 260.0, 300.0]), np.random.default_rng(3)
    side, length = rng.normal(0, 3, 5), np.full(5, 5000.0)
    drag, down = wake.wake_effect(s, side, np.zeros(5, int), np.ones(5, bool), length, wake.ERAS["2025"], tow=wake.TOW)
    for a in range(5):
        alone = np.array([wake.wake_effect(s[[a, b]], side[[a, b]], np.zeros(2, int), np.ones(2, bool), length[:2],
                                           wake.ERAS["2025"], tow=wake.TOW) for b in range(5) if b != a])[:, :, 0]
        assert (drag[a], down[a]) == pytest.approx(tuple(alone.min(axis=0)))


def test_wake_falls_off_sideways_evenly():
    down = [wake_pair(12.0, side)[1][0] for side in (0, 1, 2, 4, 8)]
    assert (np.diff(down) > 0).all() and down[-1] > 0.999
    assert wake_pair(12.0, 1.5)[1][0] == wake_pair(12.0, -1.5)[1][0]


def test_wake_works_across_the_line_and_ignores_others():
    s, length = np.array([4995.0, 5.0]), np.full(2, 5000.0)
    z, race, on = np.zeros(2), np.zeros(2, int), np.ones(2, bool)
    down = wake.wake_effect(s, z, race, on, length)[1]
    assert down[0] == pytest.approx(wake_pair(10.0)[1][0]) and down[1] == 1
    for kw in ({"race": np.array([0, 1])}, {"active": np.array([True, False])}):
        np.testing.assert_array_equal(wake_pair(10.0, **kw), 1.0)


def test_side_wind_carries_the_wake_away_from_the_line_and_towards_a_car_beside_it():
    def down(gap, side=0.0, drift=0.0):
        s = np.array([100.0, 100.0 + gap])
        return wake.wake_effect(s, np.array([side, 0.0]), np.zeros(2, int), np.ones(2, bool), np.full(2, 5000.0), drift=np.full(2, drift))[1][0]

    assert down(30.0, drift=0.05) > down(30.0) and down(30.0, drift=0.0) == wake_pair(30.0)[1][0]
    assert down(30.0, side=1.5, drift=0.05) == pytest.approx(down(30.0))        # it blew 1.5 m to the left, where this car is
    assert down(30.0, side=-1.5, drift=0.05) > down(30.0, side=1.5, drift=0.05)
    assert 1 - down(10.0, drift=0.05) > 0.85 * (1 - down(10.0))                 # close behind it has had no time to move


# ---------------------------------------------------------------- order

def test_order_gaps_and_laps():
    dist = np.array([100.0, 5200.0, -50.0, 900.0, 50.0])
    race, on = np.array([0, 0, 0, 1, 0]), np.array([True, True, True, True, False])
    r = order.race_order(dist, np.full(5, 50.0), race, on, np.full(5, 5000.0))
    np.testing.assert_array_equal(r.position, [2, 1, 3, 1, 0])
    np.testing.assert_array_equal(r.laps, [0, 1, 0, 0, 0])
    np.testing.assert_allclose(r.gap_ahead, [5100, np.inf, 150, np.inf, np.inf])
    np.testing.assert_allclose(r.gap_leader, [5100, 0, 5250, 0, 0])
    np.testing.assert_allclose(r.gap_ahead_s, [102, np.inf, 3, np.inf, np.inf])


def test_overtakes_count_real_passes_only():
    race, on = np.array([0, 0, 0, 1]), np.ones(4, bool)
    length, v = np.full(4, 5000.0), np.full(4, 50.0)
    pos = lambda d, a=on: order.race_order(np.array(d, float), v, race, a, length).position
    made, lost = order.count_overtakes(pos([30, 20, 10, 99]), pos([31, 33, 32, 1]), race)
    np.testing.assert_array_equal(made, [0, 1, 1, 0])
    np.testing.assert_array_equal(lost, [2, 0, 0, 0])
    retired = np.array([False, True, True, True])
    made, _ = order.count_overtakes(pos([30, 20, 10, 99]), pos([30, 25, 15, 99], retired), race)
    np.testing.assert_array_equal(made, 0)  # gaining a place from a retirement is not a pass


def detector(n, **kw):
    return order.DetectionLines(np.tile([[1000.0, 3000.0]], (n, 1)), np.full(n, 5000.0), **kw)


def drive(det, start, speed, steps, race=None, active=None, dt=0.05):
    start, speed = np.array(start, float), np.array(speed, float)
    n = len(start)
    race = np.zeros(n, int) if race is None else np.array(race)
    active = np.ones(n, bool) if active is None else np.array(active)
    for i in range(steps):
        out = det.update(start + speed * dt * i, start + speed * dt * (i + 1), np.full(n, i * dt), dt, race, active)
    return out


def test_drs_needs_a_car_within_one_second_at_the_line():
    # At 50 m/s: car 1 is 0.98 s behind car 0, car 2 is 1.04 s behind car 1
    det = detector(3)
    on = drive(det, [5990.0, 5941.0, 5889.0], [50, 50, 50], 60)
    np.testing.assert_array_equal(on[:, 0], [False, True, False])
    assert not on[:, 1].any()
    assert det.gap[1, 0] == pytest.approx(0.98) and det.gap[2, 0] == pytest.approx(1.04)


def test_drs_counts_lapped_cars_but_not_other_races_or_retired_cars():
    start = [5990.0, 10970.0]  # car 1 is a lap up and 20 m behind on the road
    assert drive(detector(2), start, [50, 50], 40)[1, 0]
    assert not drive(detector(2), start, [50, 50], 40, race=[0, 1]).any()
    assert not drive(detector(2), start, [50, 50], 40, active=[False, True]).any()


def test_drs_waits_for_lap_two_and_can_be_reset():
    assert not drive(detector(2), [990.0, 970.0], [50, 50], 40).any()
    assert drive(detector(2, min_laps=0), [990.0, 970.0], [50, 50], 40)[1, 0]
    det = detector(2)
    drive(det, [5990.0, 5970.0], [50, 50], 40)
    det.reset(np.array([False, True]))
    assert not det.eligible[1].any()


# ---------------------------------------------------------------- neighbours

def see(x, y, h, vx, s, race=None, active=None, k=2, length=5000.0, **kw):
    n = len(x)
    a = lambda v: np.array(v, float)
    return neighbours.nearest_cars(a(x), a(y), a(h), a(vx), np.zeros(n), a(s),
                                   np.zeros(n, int) if race is None else np.array(race),
                                   np.ones(n, bool) if active is None else np.array(active),
                                   np.full(n, length), k=k, **kw)


def test_neighbours_are_sorted_relative_and_padded():
    # Driving north; world y is ahead and world -x is to the right... so +x is right, lateral negative
    up = np.pi / 2
    out = see([0, 2, 0, -1], [0, 10, 30, -8], [up] * 4, [50, 45, 60, 55], [100, 110, 130, 92])
    assert out.shape == (4, 4, neighbours.FEATURES)
    np.testing.assert_allclose(out[0, 0], [10, -2, -5, 0, 1], atol=1e-9)
    np.testing.assert_allclose(out[0, 1], [30, 0, 10, 0, 1], atol=1e-9)
    np.testing.assert_allclose(out[0, 2], [-8, 1, 5, 0, 1], atol=1e-9)
    np.testing.assert_array_equal(out[0, 3], 0)


def test_neighbours_across_the_line_and_out_of_range():
    out = see([0, 10, 400], [0, 0, 0], [0] * 3, [50] * 3, [4995, 5, 395], max_range=200.0)
    assert out[0, 0, 4] == 1 and out[0, 1, 4] == 0
    assert out[1, 2, 4] == 1 and out[1, 2, 0] == pytest.approx(-10)


def test_cars_exactly_side_by_side_see_each_other_once():
    out = see([0, 0], [0, 3], [0, 0], [50, 50], [100, 100])
    np.testing.assert_array_equal(out[:, :, 4].sum(axis=1), 1)


def test_neighbours_ignore_other_races_and_inactive_cars():
    args = ([0, 10], [0, 0], [0, 0], [50, 50], [100, 110])
    assert not see(*args, race=[0, 1]).any()
    assert not see(*args, active=[True, False]).any()


# ---------------------------------------------------------------- all together

def field(races=64, cars=22, spacing=9.0, seed=3):
    rng = np.random.default_rng(seed)
    n = races * cars
    race = np.repeat(np.arange(races), cars)
    s = np.tile(np.arange(cars) * spacing, races) + rng.uniform(0, 3, n)
    lateral = rng.uniform(-3, 3, n)
    return dict(n=n, race=race, s=s, lateral=lateral, heading=rng.normal(0, 0.03, n),
                vx=rng.uniform(55, 60, n), vy=rng.normal(0, 0.3, n), w=rng.normal(0, 0.05, n),
                active=np.ones(n, bool), length=np.full(n, 5000.0))


def step_all(f, det):
    n, race, on, length = f["n"], f["race"], f["active"], f["length"]
    one = np.ones(n)
    hit = contact.resolve_contacts(f["s"], f["lateral"], f["heading"], f["vx"], f["vy"], f["w"], MASS * one,
                                   INERTIA * one, LENGTH * one, WIDTH * one, race, on, s=f["s"], lap_length=length)
    air = wake.wake_effect(f["s"], f["lateral"], race, on, length)
    r = order.race_order(f["s"], f["vx"], race, on, length)
    passes = order.count_overtakes(r.position, r.position, race)
    drs = det.update(f["s"], f["s"] + 3.0, np.zeros(n), 0.05, race, on)
    seen = neighbours.nearest_cars(f["s"], f["lateral"], f["heading"], f["vx"], f["vy"], f["s"], race, on, length)
    return hit, air, r, passes, drs, seen


def test_a_car_alone_gets_neutral_outputs():
    f = field(races=1, cars=1)
    hit, air, r, passes, drs, seen = step_all(f, detector(1))
    assert hit.severity[0] == 0 and hit.vx[0] == f["vx"][0]
    np.testing.assert_array_equal(air, 1.0)
    assert r.position[0] == 1 and r.gap_leader[0] == 0 and np.isinf(r.gap_ahead[0])
    assert not np.any(passes) and not drs.any() and not seen.any()


def test_races_give_the_same_result_alone_and_side_by_side():
    f = field(races=4)
    together = step_all(f, detector(f["n"]))
    pick = np.flatnonzero(f["race"] == 2)
    alone = {k: (v if k == "n" else v[pick]) for k, v in f.items()} | {"n": 22}
    single = step_all(alone, detector(22))
    np.testing.assert_array_equal(together[0].vx[pick], single[0].vx)
    np.testing.assert_array_equal(together[1][1][pick], single[1][1])
    np.testing.assert_array_equal(together[2].position[pick], single[2].position)
    np.testing.assert_array_equal(together[5][pick], single[5])


def test_order_of_cars_in_the_arrays_does_not_matter():
    f = field(races=4)
    mix = np.random.default_rng(0).permutation(f["n"])
    mixed = {k: (v if k == "n" else v[mix]) for k, v in f.items()}
    a, b = step_all(f, detector(f["n"])), step_all(mixed, detector(f["n"]))
    np.testing.assert_allclose(a[1][0][mix], b[1][0])
    np.testing.assert_array_equal(a[2].position[mix], b[2].position)
    np.testing.assert_allclose(a[5][mix], b[5])


def test_negative_race_numbers_are_rejected():
    f = field(races=1, cars=2)
    f["race"] = np.array([-1, 0])
    with pytest.raises(ValueError, match="race"):
        step_all(f, detector(2))


def test_64_races_of_22_cars_take_under_a_millisecond():
    f = field()
    det = detector(f["n"])
    step_all(f, det)
    times = []
    for _ in range(200):
        begin = time.perf_counter()
        step_all(f, det)
        times.append(time.perf_counter() - begin)
    print(f"all racing blocks: best {min(times) * 1e3:.3f} ms, median {np.median(times) * 1e3:.3f} ms")
    assert min(times) < 1e-3
