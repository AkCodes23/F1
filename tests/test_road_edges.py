"""Widths from map evidence (tools/build_widths.py) and what they must not break."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.catalog_v2 import CIRCUITS, load_track_v2
from f1sim.track.road import HALF_CAR_M, WALLED, least_margin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_widths  # noqa: E402
import measure_edges  # noqa: E402

BOOK = json.loads((ROOT / "data" / "tracks_v2" / "widths.json").read_text())


@pytest.mark.parametrize("name", BOOK)
def test_every_metre_of_a_rebuilt_circuit_says_where_its_width_comes_from(name):
    rows, track = BOOK[name]["stretches"], load_track_v2(name)[0]
    assert rows[0]["from_m"] == 0 and abs(rows[-1]["to_m"] - track.length) <= 1
    assert all(a["to_m"] == b["from_m"] for a, b in zip(rows, rows[1:]))
    assert {r["mark"] for r in rows} <= {"measured", "derived", "estimated"}
    assert sum(BOOK[name]["share"].values()) == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("name", BOOK)
def test_widths_are_those_of_a_race_circuit_and_change_gently(name):
    track = load_track_v2(name)[0]
    wide = track.w_left + track.w_right
    assert 7 < wide.min() and wide.max() < 22
    assert min(track.w_left.min(), track.w_right.min()) > 2  # the drawn line is still on the road
    assert np.abs(np.diff(wide)).max() / 2.0 < 0.35  # m per m


@pytest.mark.parametrize("name", ["Catalunya", "YasMarina", "Melbourne", "Baku", "Singapore", "Miami", "Zandvoort"])
def test_the_width_varies_along_the_lap(name):
    track = load_track_v2(name)[0]
    low, high = np.percentile(track.w_left + track.w_right, [5, 95])
    assert high - low > 1.5


def test_baku_is_narrowest_at_the_old_town():
    track = load_track_v2("Baku")[0]
    wide = track.w_left + track.w_right
    assert wide.min() == pytest.approx(7.6, abs=0.3) and 2700 < track.s[wide.argmin()] < 2820


def test_between_walls_the_whole_car_stays_inside_the_lines():
    assert least_margin("Baku", 0.0) == HALF_CAR_M == CARS["f1-2025-calibrated"].width / 2
    assert least_margin("Baku", 1.5) == 1.5 and least_margin("Monza", 0.0) == 0.0 and least_margin("Monza", -0.5) == -0.5
    assert set(WALLED) - {"LasVegas"} < set(CIRCUITS)


def test_the_cheapest_way_through_the_candidates_stays_on_one_road():
    here = [[(1.0, 0.3, 0), (-3.0, 0.1, 1), (0.0, 1.5, -1)] for _ in range(10)]
    here[4] = [(-3.0, 0.1, 1), (0.0, 1.5, -1)]  # the first road has a gap
    here[0] = here[-1] = [(1.0, 0.0, 0), (0.0, 1.5, -1)]
    left, way = build_widths.followed(here)
    assert (left[[0, 9]] == 1.0).all() and len(left) == len(way) == 10
    assert np.count_nonzero(np.diff(way)) <= 2


def test_lanes_become_metres_within_bounds():
    street = {"highway": "primary"}
    assert build_widths.lane_width(street | {"lanes": "4"}, 9) == pytest.approx(4 * 3.25 - 1)
    assert build_widths.lane_width(street | {"lanes": "2"}, 9) is None and build_widths.lane_width(street | {"lanes": "7"}, 9) == 15
    assert build_widths.lane_width(street, 9) is None and build_widths.lane_width({"highway": "raceway", "width": "10"}, 9) == 10


@pytest.mark.skipif(not (ROOT / "data" / "local" / "osm").exists(), reason="the maps are not on this computer")
def test_building_twice_changes_nothing_and_leaves_the_line_alone(tmp_path, monkeypatch):
    before = (ROOT / "data" / "tracks_v2" / "Imola.csv").read_text()
    (tmp_path / "Imola.csv").write_text(before)
    monkeypatch.setattr(build_widths, "OUT", tmp_path)
    build_widths.build("Imola")
    old, new = (np.loadtxt(p, delimiter=",", comments="#") for p in (ROOT / "data/tracks_v2/Imola.csv", tmp_path / "Imola.csv"))
    assert np.array_equal(old[:, [0, 1, 4, 5]], new[:, [0, 1, 4, 5]]) and np.allclose(old, new, atol=1e-5)


def painted_road(edge: np.ndarray, wall_m: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """(m to the left, colour) of grey road with a white line on both sides at `edge` and a brighter wall further out."""
    lateral = np.arange(16.0, -16.01, -measure_edges.ACROSS_M)
    out = np.abs(lateral)[None] - edge[:, None]
    grey = np.where(out < 0, 110.0, 130.0) + 90 * ((out >= 0) & (out < 0.3)) + 120 * ((out > wall_m) & (out < wall_m + 0.5))
    return lateral, np.repeat((grey + np.random.default_rng(2).normal(0, 4, grey.shape))[..., None], 3, axis=2)


def test_the_painted_line_is_followed_and_not_the_wall_behind_it():
    s = np.arange(0, 800, measure_edges.ALONG_M)
    edge = 6.0 + 1.5 * np.sin(2 * np.pi * s / 800)
    lateral, colour = painted_road(edge)
    colour[300:360] = 110.0  # 30 m where nothing is painted
    for side in (-1, 1):
        found, seen = measure_edges.followed(*measure_edges.contrast(colour, lateral, side, "white"), np.full(len(s), 6.5))
        smooth, measured = measure_edges.filled(s, found, seen, np.full(len(s), 6.5), 800.0)
        assert seen.mean() > 0.9 and measured.all()
        assert smooth == pytest.approx(edge + measure_edges.LINE_M, abs=0.3)


def test_where_a_photo_shows_no_line_for_long_the_old_edge_stays():
    s = np.arange(0, 800, measure_edges.ALONG_M)
    seen = (s < 300) | (s > 300 + 2 * measure_edges.GAP_M)
    edge, measured = measure_edges.filled(s, np.full(len(s), 7.0), seen, np.full(len(s), 5.0), 800.0)
    assert not measured[(s > 301) & (s < 419)].any() and edge[np.searchsorted(s, 360)] == pytest.approx(5.0)
