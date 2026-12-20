"""The real pit lanes (data/pit_lanes, race/real_pitlanes.py) and the way cars are taken through them."""
from pathlib import Path

import numpy as np
import pytest

from f1sim.car.condition_params import HARD
from f1sim.race.drivers import RaceDrivers
from f1sim.race.pitlane import LANE_TO_BOX_M, TEAMS, pit_lane
from f1sim.race.race import Race
from f1sim.race.real_pitlanes import real_lane
from f1sim.race.strategy import Decision
from f1sim.track.catalog import load_track
from f1sim.track.catalog_v2 import CIRCUITS, load_track_v2

if not (Path(__file__).parents[1] / "data/pit_lanes/lanes.json").exists():
    pytest.skip("the real pit lanes are not in this copy", allow_module_level=True)

# Median over a real race of (time between the limit lines - standing time), s. From OpenF1 race books, 2025 races (Las Vegas 2024).
REAL_LANE_LESS_STOP_S = {"Monza": 22.07, "Silverstone": 26.25, "Spa": 21.0, "Suzuka": 20.93, "Budapest": 19.06,
                         "Spielberg": 19.05, "YasMarina": 19.26, "Montreal": 21.08, "Austin": 21.51, "Monaco": 21.72,
                         "Singapore": 21.41, "Jeddah": 17.99, "Shanghai": 20.04, "MexicoCity": 19.87, "SaoPaulo": 20.87, "Imola": 27.61,
                         "Lusail": 25.79, "Miami": 19.82, "LasVegas": 18.73, "Zandvoort": 15.0,
                         "Baku": 17.84}  # no stop recorded: published visit of 2025 less 1.97 s, the median difference elsewhere


@pytest.fixture(scope="module", params=sorted(CIRCUITS))
def placed(request):
    track = load_track_v2(request.param)[0]
    return track, pit_lane(track)


def test_every_circuit_has_its_real_lane(placed):
    track, lane = placed
    assert lane.real and lane.side == (1 if track.name in {"Montreal", "Austin", "Singapore", "Jeddah", "Baku", "SaoPaulo", "LasVegas"} else -1)
    assert lane.speed_limit == pytest.approx((60 if track.name == "Monaco" else 80) / 3.6)


def test_it_leaves_and_joins_the_road_without_an_angle(placed):
    track, lane = placed
    for k, s in ((0, lane.entry_s), (-1, lane.exit_s)):
        found = track.project(lane.x[k], lane.y[k], hint_s=s)
        assert found.on_track
        along = track.pose_at(found.s, found.lateral)[2]
        assert abs(np.angle(np.exp(1j * (lane.heading[k] - along)))) < np.radians(8)


def test_progress_along_the_road_never_goes_back(placed):
    track, lane = placed
    way = np.unwrap(lane.track_s, period=track.length)
    assert (np.diff(way) >= 0).all() and 250 < way[-1] - way[0] < 1450  # 1403 m at Interlagos
    assert (np.diff(lane.d) > 0).all() and lane.d[-1] == lane.length


def test_the_limited_part_and_the_boxes_are_clear_of_every_road(placed):
    track, lane = placed
    limited = (lane.d > lane.limit_start + 45) & (lane.d < lane.limit_end - 10) & ~lane.tunnel
    for x, y in zip(lane.x[limited][::5], lane.y[limited][::5]):
        assert not track.project(x, y).on_track
    assert lane.garage_side == (lane.side if track.name != "Monaco" else -lane.side)
    assert lane.clearance > 0 and len(lane.box_d) == TEAMS
    assert lane.box_d[0] > lane.limit_start + 5 and lane.box_d[-1] < lane.limit_end - 5
    beside = np.hypot(*(np.array(lane.pose_at(lane.box_d))[:2] - [lane.box_x, lane.box_y]))
    assert np.allclose(beside, LANE_TO_BOX_M, atol=0.05)


def test_only_yas_marina_goes_under_the_circuit(placed):
    track, lane = placed
    inside = (lane.d > 70) & (lane.d < lane.length - 70)
    under = [bool(t) for x, y, t in zip(lane.x[inside], lane.y[inside], lane.tunnel[inside])
             if track.project(x, y).on_track and abs(track.project(x, y).lateral) < 1.0]
    assert bool(under) == (track.name == "YasMarina") and all(under)


def test_an_older_layout_keeps_the_approximate_lane():
    assert real_lane(load_track("YasMarina")) is None and not pit_lane(load_track("YasMarina")).real
    assert pit_lane(load_track("Monza")).real  # the same road in both catalogues
    assert not pit_lane(load_track_v2("Monza")[0], side="left").real  # somebody wants it elsewhere


def stopping(name, stand_s=None):
    """One car drives in, stops and leaves again. Returns the race and its record (t, d, speed, distance, inside)."""
    race = Race(name, cars=1, laps=3, wearing=True, pits=True, fuel=20)
    race.pits._strategist = lambda now, model: Decision(HARD if not now.used else None, 0.0, "told to")
    lap, lane = race.sim.tracks[0].length, race.pits.lane
    start = (lane.entry_s - 600) % lap
    ideal = race.pits._ideal[np.searchsorted(race.pits._at, start) % len(race.pits._ideal)]
    race.place(0, distance=start, speed=0.6 * float(ideal))
    drivers, rows = RaceDrivers(race), []
    while (not race.pits.stops[0] or race.pits.inside[0] or race.t - rows[-1][0] > 1) and race.t < 120:
        race.step(drivers.act())
        rows.append((race.t, race.pits._d[0], race.sim.v[0], race.distance[0], race.pits.inside[0]))
    for _ in range(80):
        race.step(drivers.act())
        assert not race.sim.off[0], "off the road after the exit"
    return race, np.array(rows, dtype=float)


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_a_car_enters_stops_and_leaves(name):
    race, rows = stopping(name)
    lane, t, d, v, inside = race.pits.lane, *rows[:, [0, 1, 2]].T, rows[:, 4] > 0
    assert race.pits.stops[0] == 1 and not race.out.any() and race.hits.sum() == 0
    limited = inside & (d > lane.limit_start + 3) & (d < lane.limit_end - 3)
    assert (v[limited] <= lane.speed_limit + 0.6).all()
    assert v[inside].max() < race.pits._ideal.max()
    assert np.diff(rows[:, 3]).min() > -1.0 and np.diff(rows[:, 3]).max() < 12.0
    if name in REAL_LANE_LESS_STOP_S:
        between = np.interp([lane.limit_start, lane.limit_end], d[inside], t[inside])
        assert np.diff(between)[0] - 2.5 == pytest.approx(REAL_LANE_LESS_STOP_S[name], abs=1.6)
