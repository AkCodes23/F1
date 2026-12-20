"""Starting grid and pit lane on every circuit."""
import numpy as np
import pytest

from f1sim.race import contact, grid, pitlane
from f1sim.track.catalog import CIRCUITS, load_track

ALL = sorted(CIRCUITS)
LENGTH, WIDTH = 5.6, 2.0


@pytest.fixture(scope="module", params=ALL)
def track(request):
    return load_track(request.param)


# ---------------------------------------------------------------- starting grid

def corners(x, y, heading, length=LENGTH, width=WIDTH):
    c, s = np.cos(heading), np.sin(heading)
    return [(x + a * c - b * s, y + a * s + b * c)
            for a in (length / 2, -length / 2) for b in (width / 2, -width / 2)]


def assert_on_road(track, g):
    for i in range(len(g.s)):
        for px, py in corners(g.x[i], g.y[i], g.heading[i]):
            assert track.project(px, py, hint_s=g.s[i]).on_track, f"{track.name} slot {i + 1}"


def test_grid_cars_are_fully_on_the_road_and_do_not_touch(track):
    g = grid.starting_grid(track)
    assert len(g.s) == grid.CARS == 16
    assert_on_road(track, g)
    zero, one = np.zeros(16), np.ones(16)
    hit = contact.resolve_contacts(g.x, g.y, g.heading, zero, zero, zero, 800 * one, 1200 * one,
                                   LENGTH * one, WIDTH * one, np.zeros(16, int), np.ones(16, bool))
    np.testing.assert_array_equal(hit.x, g.x)
    np.testing.assert_array_equal(hit.y, g.y)


def test_grid_spacing_and_staggering(track):
    g = grid.starting_grid(track)
    np.testing.assert_allclose(np.diff(g.distance), -8.0)
    np.testing.assert_allclose(g.s, g.distance % track.length)
    assert (np.sign(g.lateral[::2]) == np.sign(g.lateral[0])).all()
    assert (np.sign(g.lateral[1::2]) == -np.sign(g.lateral[0])).all()
    assert (np.abs(g.lateral) > 1.0).all()  # columns stay a car width apart


def test_pole_nose_is_behind_the_start_line(track):
    g = grid.starting_grid(track, first_gap=3.0)
    assert grid.start_line(track) - (g.distance[0] + LENGTH / 2) == pytest.approx(3.0)


def test_pole_side_can_be_chosen(track):
    assert grid.starting_grid(track, pole_side="left").lateral[0] > 0
    assert grid.starting_grid(track, pole_side="right").lateral[0] < 0
    with pytest.raises(ValueError, match="pole_side"):
        grid.starting_grid(track, pole_side="middle")


def test_default_pole_is_outside_the_first_corner():
    sides = {n: grid.starting_grid(load_track(n)).lateral[0] > 0 for n in ALL}
    assert {n for n in ALL if not sides[n]} == {"Austin", "YasMarina", "Montreal"}  # first corner turns left


def test_grid_wraps_past_the_finish_line():
    track = load_track("Monza")
    g = grid.starting_grid(track, start_line_s=0.0)
    assert g.s[0] > track.length - 10 and (np.diff(g.s) < 0).all()
    assert (g.distance < 0).all()
    assert_on_road(track, g)


def test_grid_columns_are_wider_on_a_wider_road():
    narrow, wide = load_track("Monza"), load_track("Budapest")
    spread = [np.abs(grid.starting_grid(t).lateral).mean() for t in (narrow, wide)]
    assert spread[1] > spread[0]


# ---------------------------------------------------------------- pit lane

def test_pit_lane_is_clear_of_every_part_of_the_circuit(track):
    p = pitlane.pit_lane(track)
    assert p.clearance > 0
    inside = (p.d >= p.limit_start) & (p.d <= p.limit_end)
    for x, y, s in zip(p.x[inside][::5], p.y[inside][::5], p.track_s[inside][::5]):
        assert not track.project(x, y).on_track
        assert not track.project(x, y, hint_s=s).on_track
    for x, y, h in zip(p.box_x, p.box_y, p.box_heading):
        assert not any(track.project(*c).on_track for c in corners(x, y, h))


def test_pit_lane_starts_and_ends_on_the_road(track):
    p = pitlane.pit_lane(track)
    for x, y, s in ((p.x[0], p.y[0], p.entry_s), (p.x[-1], p.y[-1], p.exit_s)):
        found = track.project(x, y, hint_s=s)
        assert found.on_track
        assert track.wrap_delta(found.s - s) == pytest.approx(0.0, abs=0.5)
    assert 0 < (p.exit_s - p.entry_s) % track.length < 1300  # a real one may cut a corner


def test_pit_lane_is_smooth_and_drivable(track):
    p = pitlane.pit_lane(track)
    assert (np.diff(p.d) > 0).all()
    turn = np.abs(np.diff(np.unwrap(p.heading)) / np.diff(p.d))
    if p.real:  # its hairpins are driven more slowly than the limit (race/pitstops.py)
        turn = turn[(p.d[1:] > p.box_d[0]) & (p.d[1:] < p.box_d[-1])]
    assert turn.max() * p.speed_limit ** 2 < 2.0 * 9.81


def test_pit_boxes_are_ordered_spaced_and_in_the_limited_zone(track):
    p = pitlane.pit_lane(track)
    assert len(p.box_d) == 11
    assert ((np.diff(p.box_d) > 14.5) & (np.diff(p.box_d) < 20.5)).all()
    assert p.box_d[0] - LENGTH > p.limit_start and p.box_d[-1] + LENGTH < p.limit_end
    x, y, h = p.box_pose(3)
    assert (x, y, h) == (p.box_x[3], p.box_y[3], p.box_heading[3])
    lane_x, lane_y, _ = p.pose_at(p.box_d)
    assert (np.hypot(p.box_x - lane_x, p.box_y - lane_y) > WIDTH).all()  # room to pass a stopped car


def test_pit_pose_interpolates_and_clamps():
    p = pitlane.pit_lane(load_track("Suzuka"))
    x, y, h = p.pose_at(np.array([-5.0, p.d[10], p.length + 5]))
    np.testing.assert_allclose(x, [p.x[0], p.x[10], p.x[-1]])
    np.testing.assert_allclose(y, [p.y[0], p.y[10], p.y[-1]])
    np.testing.assert_allclose(p.track_s_at(p.d[:5]), p.track_s[:5])


def test_pit_side_and_speed_limit():
    monza, melbourne = load_track("Monza"), load_track("Melbourne")
    assert pitlane.pit_lane(monza, side="left").side == 1
    assert pitlane.pit_lane(monza, side="right").side == -1
    assert pitlane.pit_lane(monza).speed_limit == pytest.approx(80 / 3.6)
    assert pitlane.pit_lane(melbourne).speed_limit == pytest.approx(80 / 3.6)  # driven there in 2025, see pitlane.py
    assert pitlane.pit_lane(monza, speed_limit_kmh=60).speed_limit == pytest.approx(60 / 3.6)
    with pytest.raises(ValueError, match="side"):
        pitlane.pit_lane(monza, side="up")


def test_a_full_field_is_eight_teams_of_two():
    """Decided 2026-12-21: 16 cars everywhere, not 22."""
    import inspect

    from f1sim.race import sessions
    from f1sim.viewer.grand_prix import RaceSession

    assert grid.CARS == sessions.FULL_FIELD == 16
    assert len(grid.starting_grid(load_track("Spielberg")).s) == 16
    assert inspect.signature(RaceSession).parameters["cars"].default == 16
