"""The corner-by-corner check, on made-up laps whose answers are known. No simulator and no real data needed."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.track.model import Track
from f1sim.validate_corners import (compare_corners, compare_inputs, estimated_steering, lifts, pedal_shares, summary,
                                    versus)
from f1sim.validate_traces import NoLap, Trace, flying_lap, lay_on_road, seen_like

LENGTH, WHEELBASE = 3000.0, 3.6
RADIUS = LENGTH / (2 * np.pi)
REAL_DT, SIM_DT = 0.25, 0.05
FIRST, SECOND = (800, 1000, 1400, 20.0), (1600, 1800, 2200, 20.0)  # brakes at, slowest at, fast again at, m/s there


def made_up(dt, turns=(FIRST,), lift=None, brakes=True) -> Trace:
    """80 m/s on a circular road, slowing down evenly per metre for each turn. Full throttle 50 m after its apex."""
    at = np.array([0.0] + [x for turn in turns for x in turn[:3]] + [LENGTH])
    fine = np.arange(0, LENGTH + 0.1, 0.1)
    speed = np.interp(fine, at, [80.0] + [x for turn in turns for x in (80.0, turn[3], 80.0)] + [80.0])
    clock = np.concatenate([[0.0], np.cumsum(0.2 / (speed[1:] + speed[:-1]))])
    t = np.arange(0, clock[-1], dt)
    s = np.interp(t, clock, fine)
    throttle, brake = np.full(len(s), 100.0), np.zeros(len(s), dtype=bool)
    for start, apex, _, _ in turns:
        throttle[(s >= start) & (s < apex)] = 0.0
        throttle[(s >= apex) & (s < apex + 50)] = 50.0
        brake |= (s >= start) & (s < apex) & brakes
    if lift:
        throttle[(s >= lift[0]) & (s < lift[1])] = 40.0
    return Trace(float(clock[-1]), t, s, np.interp(s, fine, speed), throttle, brake, np.full(len(s), 3.0),
                 RADIUS * np.cos(s / RADIUS), RADIUS * np.sin(s / RADIUS), np.zeros(len(s)), np.full(len(s), np.nan))


def corners_of(real: Trace, ours: Trace) -> list[dict]:
    return compare_corners(real, seen_like(ours, real, LENGTH), LENGTH)


def test_the_braking_point_is_found_to_within_half_a_sample():
    real = made_up(REAL_DT)
    (corner,) = corners_of(real, made_up(SIM_DT))
    # Brakes go on 200 m before the apex; samples are 20 m apart there. The apex itself is known to a few metres.
    assert corner["at_m"] == pytest.approx(1000, abs=6)
    assert corner["at_m"] + corner["braking_m"]["real"] == pytest.approx(800, abs=11)


def test_earlier_braking_is_reported_with_the_right_sign():
    (corner,) = corners_of(made_up(REAL_DT), made_up(SIM_DT, [(740, 1000, 1400, 20.0)]))
    assert corner["braking_m"]["verdict"] == "differs"
    assert corner["braking_m"]["difference"] == pytest.approx(-60, abs=25)  # a sample each way, and 4 m of the simulation


def test_the_same_lap_shows_no_difference_at_either_sample_rate():
    real = made_up(REAL_DT, [FIRST, SECOND])
    rows = corners_of(real, made_up(SIM_DT, [FIRST, SECOND]))
    assert len(rows) == 2
    assert not [k for row in rows for k, v in row.items() if isinstance(v, dict) and v["verdict"] == "differs"]


def test_a_difference_below_the_resolution_is_not_reported():
    assert versus(100.0, 100.5, 1.0)["verdict"] == "within resolution" and versus(100.0, 100.5, 1.0)["difference"] is None
    assert versus(100.0, 103.0, 1.0)["difference"] == pytest.approx(3.0)
    assert versus(None, 103.0, 1.0)["verdict"] == versus(3, np.nan, 1.0)["verdict"] == "missing"


def test_the_worst_corner_comes_first():
    slower = (1600, 1800, 2200, 15.0)
    rows = corners_of(made_up(REAL_DT, [FIRST, SECOND]), made_up(SIM_DT, [FIRST, slower]))
    assert [row["corner"] for row in rows] == [2, 1]
    # 100 m either side of the apex: 8.07 s instead of 6.78 s
    assert rows[0]["time_s"]["difference"] == pytest.approx(1.28, abs=0.15)
    assert rows[1]["time_s"]["verdict"] == "within resolution"
    group = summary([{"circuit": "made up", "corners": rows}])
    assert group["time_s"]["corners"] == 2 and group["time_s"]["corners_that_differ"] == 1


def test_a_corner_without_braking_is_missing_not_zero():
    (corner,) = corners_of(made_up(REAL_DT, brakes=False), made_up(SIM_DT))
    assert corner["braking_m"]["verdict"] == "missing" and corner["braking_m"]["difference"] is None


def test_pedal_shares_match_the_made_up_lap():
    # 43.86 s in all; braking 200 ln(4) / 60 = 4.62 s; half throttle 50 ln(1.375) / 7.5 = 2.12 s
    shares = pedal_shares(made_up(SIM_DT))
    assert shares["braking"] == pytest.approx(0.105, abs=0.005)
    assert shares["full_throttle"] == pytest.approx(0.846, abs=0.005)
    assert shares["coasting"] == 0


def test_lifts_count_the_same_at_both_sample_rates():
    real, ours = made_up(REAL_DT), made_up(SIM_DT, lift=(2000, 2080))
    assert lifts(real) == (1, 0)
    assert lifts(ours) == lifts(seen_like(ours, real, LENGTH)) == (2, 1)


def test_the_same_lap_has_the_same_inputs():
    real = made_up(REAL_DT)
    same = compare_inputs(real, seen_like(made_up(SIM_DT), real, LENGTH), LENGTH, WHEELBASE)
    assert same["brake_agreement"] == same["brake_overlap"] == 1
    assert same["throttle_rms_points"] < 12 and same["throttle_correlation"] > 0.9  # only at the switches
    assert "ESTIMATE" in same["steering_estimated"]["note"]
    assert same["steering_estimated"]["method_error_deg"] is None  # no true angle to check against


@pytest.mark.parametrize("dt", [SIM_DT, REAL_DT])
def test_estimated_steering_on_a_circle_is_the_textbook_angle(dt):
    lap, expected = made_up(dt), np.degrees(np.arctan(WHEELBASE / RADIUS))
    assert estimated_steering(lap, LENGTH, WHEELBASE) == pytest.approx(expected, rel=0.05)
    mirrored = replace(lap, y=-lap.y)
    assert estimated_steering(mirrored, LENGTH, WHEELBASE) == pytest.approx(-expected, rel=0.05)


def test_positions_in_other_axes_are_laid_on_the_road():
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = 500 + 80 * np.cos(2 * angle) + 50 * np.cos(3 * angle)
    track = Track.from_centreline("blob", np.column_stack([r * np.cos(angle), r * np.sin(angle)]), np.full(400, 6.0),
                                  np.full(400, 6.0))
    true = np.linspace(0, track.length, 300, endpoint=False)
    points = np.column_stack([np.interp(true, track.s, track.centre[:, k], period=track.length) for k in (0, 1)])
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    raw = 1.01 * points @ turn.T + [300.0, -800.0]
    guess = true + 15 * np.sin(2 * np.pi * true / track.length)  # what adding up the speed gets wrong
    laid, place, offset, outside = lay_on_road(track, raw, guess)
    assert np.abs(laid - points).max() < 1 and np.abs(place - true).max() < 1
    assert np.abs(offset).max() < 1 and not outside.any()


def table(**changes) -> dict[str, np.ndarray]:
    """A standing lap of 30 s, a flying lap of 20 s and the start of a third on a 1000 m circuit."""
    rows = {"stint": [1] * 7, "lap": [1, 1, 1, 2, 2, 2, 3], "time": [10, 20, 29, 31, 40, 49, 51],
            "lap_time": [10, 20, 29, 1, 10, 19, 1], "distance": [100, 500, 900, 50, 500, 950, 50], "speed": [180] * 7,
            "brake": [0, 4, 6, 0, 4, 6, 0]}
    rows |= {name: [0] * 7 for name in ("throttle", "gear", "x", "y", "offset", "steer_angle", "off_track")} | changes
    return {name: np.array(column, dtype=float) for name, column in rows.items()}


def test_the_flying_lap_is_taken_from_a_telemetry_table():
    lap = flying_lap(table(), 1000.0)
    assert lap.lap_s == pytest.approx(20) and lap.s.tolist() == [50, 500, 950]
    assert lap.v == pytest.approx(50) and lap.brake.tolist() == [False, False, True]


def test_a_lap_off_the_track_or_from_the_simple_car_is_refused():
    with pytest.raises(NoLap, match="flying lap"):
        flying_lap(table(off_track=[0, 0, 0, 0, 1, 0, 0]), 1000.0)
    with pytest.raises(NoLap, match="dynamic car"):
        flying_lap({name: column for name, column in table().items() if name != "gear"}, 1000.0)
