"""The pit lanes that everybody has (data/pit_lanes_osm): from the map alone, used where data/pit_lanes is missing."""
import json

import numpy as np
import pytest

from f1sim.race import real_pitlanes
from f1sim.race.pitlane import TEAMS, pit_lane
from f1sim.race.real_pitlanes import MAP_DIR, measured, real_lane
from f1sim.realism.pits import visit
from f1sim.track.catalog_v2 import CIRCUITS, load_track_v2

MAPPED = sorted(set(CIRCUITS) - {"Melbourne", "Monaco"})  # there the map has no whole lane


@pytest.fixture(scope="module", autouse=True)
def fresh_clone(tmp_path_factory):
    """As in a new copy of the repository, without data/pit_lanes."""
    kept = real_pitlanes.DATA_DIR
    real_pitlanes.DATA_DIR = tmp_path_factory.mktemp("no_pit_lanes")
    forget = lambda: (real_pitlanes._book.cache_clear(), real_pitlanes._read.cache_clear())
    forget()
    yield
    real_pitlanes.DATA_DIR = kept
    forget()


def test_nothing_from_the_recordings_is_in_the_repository():
    book = json.loads((MAP_DIR / "lanes.json").read_text(encoding="utf8"))
    assert {about[k] for about in book.values() for k in ("limit_source", "boxes_source")} == {"estimate"}
    assert not any(k.startswith("cars_") for about in book.values() for k in about)
    for name in book:
        rows = (MAP_DIR / f"{name}.csv").read_text(encoding="utf8").splitlines()
        assert "OpenStreetMap" in rows[0] and {row.split(",")[2] for row in rows[1:]} == {"osm", "estimate"}


@pytest.mark.parametrize("name", MAPPED)
def test_the_lane_is_the_mapped_one_and_its_boxes_fit(name):
    lane = pit_lane(load_track_v2(name)[0])
    assert lane.real and not measured(name)
    assert len(lane.box_d) == TEAMS and lane.clearance > 0
    assert lane.limit_start + 5 < lane.box_d[0] and lane.box_d[-1] < lane.limit_end - 5


def test_where_the_map_has_no_lane_it_stays_approximate():
    for name in ("Melbourne", "Monaco"):
        assert real_lane(load_track_v2(name)[0]) is None


@pytest.mark.parametrize("name", MAPPED)
def test_a_car_enters_stops_and_leaves(name):
    race, rows, went_off = visit(name)
    assert race.pits.lane.real and race.pits.stops[0] == 1
    assert not went_off and not race.out.any() and race.hits.sum() == 0
    inside, lane = rows[:, 4] > 0, race.pits.lane
    limited = inside & (rows[:, 1] > lane.limit_start + 3) & (rows[:, 1] < lane.limit_end - 3)
    assert (rows[limited, 2] <= lane.speed_limit + 0.6).all() and np.isfinite(rows).all()
