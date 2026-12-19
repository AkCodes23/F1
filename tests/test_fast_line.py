"""The line with the least lap time."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track import fast_line as module
from f1sim.track.fast_line import _gradient, _Limits, _road_at, _shape, cached_fast_line, fast_line, lap_time
from f1sim.track.line import EDGE_MARGIN_M, line_through, racing_line
from f1sim.track.model import Track
from f1sim.track.road import Road, load_road

CAR = CARS["f1-2025"]
NAME = "Spielberg"


def flat_road(points, half_width=6.0):
    track = Track.from_centreline("toy", points, np.full(len(points), half_width), np.full(len(points), half_width))
    flat = np.zeros(len(track.s))
    return Road(track, flat, flat, flat, flat, flat > 0, flat > 0)


def ring(radius=60.0):
    angle = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    return flat_road(radius * np.column_stack([np.cos(angle), np.sin(angle)]))


@pytest.fixture(scope="module")
def real():
    road = load_road(NAME, CAR)
    return road, racing_line(road.track), fast_line(road, CAR)


def test_compiled_lap_time_agrees_with_speed_profile(real):
    road, start, _ = real
    k, ds = start.curvature, np.full(len(start.s), start.length / len(start.s))
    limits = _Limits.of(CAR)
    seconds = _gradient(k, ds, _road_at(road, CAR, start.points), limits.table, limits.power, limits.lift)[0]
    assert seconds == pytest.approx(lap_time(road, CAR, start), abs=2e-3)


def test_gradient_agrees_with_small_changes(real):
    road, start, _ = real
    limits, along = _Limits.of(CAR), _road_at(road, CAR, start.points)
    angle = 2 * np.pi * np.arange(len(start.s)) / len(start.s)
    cost = lambda p: _gradient(*_shape(p)[:2], along, limits.table, limits.power, limits.lift)
    k, _, back = _shape(start.points)
    _, by_k, by_ds, _ = cost(start.points)
    for waves in (5, 23, 60):
        move = np.column_stack([np.sin(waves * angle), np.cos(waves * angle)])
        measured = (cost(start.points + 1e-3 * move)[0] - cost(start.points - 1e-3 * move)[0]) / 2e-3
        assert np.sum(back(by_k, by_ds) * move) == pytest.approx(measured, rel=0.1, abs=0.01)


@pytest.mark.parametrize("car", ["f1", "f1-2025"])
def test_on_a_ring_the_inside_is_fastest(car):
    road, radii = ring(), np.arange(54.0 + EDGE_MARGIN_M, 66.0 - EDGE_MARGIN_M, 0.5)
    circles = [lap_time(road, CARS[car], line_through(road.track, road.track.centre * r / 60.0)) for r in radii]

    outside = line_through(road.track, road.track.centre * radii[-1] / 60.0)

    line = fast_line(road, CARS[car], start=outside)

    assert np.argmin(circles) == 0  # although the outside has the least curvature
    assert lap_time(road, CARS[car], line) == pytest.approx(min(circles), rel=5e-3)
    assert np.hypot(*line.points.T) == pytest.approx(54.0 + EDGE_MARGIN_M, abs=0.1)


def test_it_is_clearly_faster_than_the_line_of_least_curvature(real):
    road, start, line = real
    assert lap_time(road, CAR, line) < lap_time(road, CAR, start) - 0.5


def test_it_returns_the_start_if_nothing_is_better(real, monkeypatch):
    road, start, _ = real
    monkeypatch.setattr(module._Round, "improve", lambda self, low, high: 0.5 * np.sin(np.arange(len(low))))
    assert fast_line(road, CAR, start=start) is start


def test_it_keeps_the_margin_as_well_as_the_old_line(real):
    road, start, line = real
    def least(l):
        right, left = np.array([road.track.widths_at(s) for s in l.station_s]).T
        return np.minimum(left - l.offset, right + l.offset).min()
    assert least(line) > min(least(start), EDGE_MARGIN_M) - 0.05


def test_it_is_closed_and_smooth(real):
    _, start, line = real
    gaps = np.hypot(*(np.roll(line.points, -1, axis=0) - line.points).T)
    assert gaps == pytest.approx(line.length / len(line.s), rel=0.01)  # the last gap too: it is closed
    rate = lambda l: np.abs(np.roll(l.curvature, -1) - l.curvature).max() * len(l.s) / l.length
    assert 1 / np.abs(line.curvature).max() > 8
    assert rate(line) < 1.5 * rate(start)
    assert line.station_s[0] < 10 or line.station_s[0] > real[0].track.length - 10


def test_it_is_the_same_every_time(real):
    assert np.array_equal(fast_line(real[0], CAR).points, real[2].points)


@pytest.mark.parametrize("wrong", [{"margin": np.nan}, {"margin": 50.0}, {"price": 0.0}, {"price": np.nan}])
def test_bad_numbers_are_refused(wrong):
    with pytest.raises(ValueError):
        fast_line(ring(), CAR, **wrong)


def test_the_cache_returns_the_same_line_and_knows_cars_and_margins_apart(tmp_path, monkeypatch):
    road, calls = ring(), []
    monkeypatch.setattr(module, "fast_line", lambda *a: calls.append(a) or racing_line(road.track, a[2]))
    first, again = (cached_fast_line(road, CAR, 0.7, tmp_path) for _ in range(2))
    assert len(calls) == 1 and all(np.array_equal(a, b) for a, b in zip(vars(first).values(), vars(again).values()))
    cached_fast_line(road, replace(CAR, power=6e5), 0.7, tmp_path)
    cached_fast_line(road, CAR, 1.0, tmp_path)
    assert len(calls) == 3 and len(list(tmp_path.iterdir())) == 3


def test_a_damaged_cache_file_is_replaced(tmp_path, monkeypatch):
    road = ring()
    monkeypatch.setattr(module, "fast_line", lambda *a: racing_line(road.track, a[2]))
    line = cached_fast_line(road, CAR, 0.7, tmp_path)
    next(tmp_path.iterdir()).write_bytes(b"PK\x03\x04 cut short")
    assert np.array_equal(cached_fast_line(road, CAR, 0.7, tmp_path).points, line.points)
