"""Timed stops of many cars (realism/stops.py) and the braking force fitted to them (calibrate.py). No real laps needed."""
import numpy as np
import pytest

from f1sim.calibrate import best_brakes
from f1sim.car.params import CARS
from f1sim.realism import stops
from f1sim.track.road import load_road
from f1sim.validate_traces import Trace

LENGTH = load_road("Monza", CARS["f1-2025"]).track.length


def stopping(decel: float, out: float = 8.0) -> Trace:
    """A lap at 84 m/s with one stop to 20 m/s that begins 2,000 m after the line."""
    t, v, s = [0.0], [84.0], [0.0]
    while s[-1] < LENGTH:
        slow, fast = 2000 < s[-1] and v[-1] > 20 and s[-1] < 2700, s[-1] >= 2700 and v[-1] < 84
        v.append(v[-1] + 0.02 * (-decel if slow else out if fast else 0.0))
        s.append(s[-1] + 0.02 * v[-1])
        t.append(t[-1] + 0.02)
    t, v, s = map(np.array, (t, v, s))
    nothing = np.zeros(len(t))
    return Trace(float(t[-1]), t, s, v, nothing, nothing > 0, nothing, nothing, nothing, nothing, nothing)


def logged(folder, laps: list[Trace]):
    """The laps as OpenF1 files hold them: 4 samples a second, each car at other moments."""
    out = {}
    for k, lap in enumerate(laps):
        t = np.arange(0.03 * k, lap.lap_s, 0.25)
        out[f"{k}_car"] = np.column_stack([t, 3.6 * np.interp(t, lap.t, lap.v), *np.zeros((4, len(t)))])
        out[f"{k}_lap_s"] = lap.lap_s
    (folder / "Monza").mkdir()
    np.savez(folder / "Monza" / "qualifying.npz", **out)
    return folder


def test_a_stop_is_timed_between_two_speeds_and_an_interrupted_one_does_not_count():
    t, kmh = np.arange(8.0), np.array([320, 310, 270, 230, 190, 150, 110, 100.0])
    assert stops.slowings(t, kmh, 300, 250) == [(pytest.approx(1.25), pytest.approx(1.25))]
    assert stops.slowings(t, np.array([320, 310, 270, 280, 240, 150, 110, 100.0]), 300, 250) == []


def test_equal_brakes_read_equal_and_harder_ones_shorter_though_the_sampling_hides_part_of_it(tmp_path):
    folder = logged(tmp_path, [stopping(40.0)] * 6)
    same, harder = (stops.stops("Monza", stopping(a), folder) for a in (40.0, 48.0))
    for span in ((250, 200), (200, 150), (150, 100)):
        (real, ours), = same[span]
        assert ours == pytest.approx(real, rel=0.03)
        (real, ours), = harder[span]
        assert 0.98 * real / 1.2 < ours < 0.95 * real


def test_a_drive_out_of_a_corner_is_timed_and_an_interrupted_one_does_not_count():
    t, kmh = np.arange(6.0), np.array([80, 100, 130, 150, 180, 200.0])
    assert stops.gains(t, kmh, 90, 140) == [(pytest.approx(2.5), pytest.approx(2.0))]
    assert stops.gains(t, np.array([80, 100, 130, 120, 150, 200.0]), 90, 140) == []


def test_a_car_that_drives_out_harder_reads_shorter(tmp_path):
    folder = logged(tmp_path, [stopping(40.0)] * 6)
    same, harder = (stops.exits("Monza", stopping(40.0, out), folder) for out in (8.0, 9.6))
    for span in ((90, 140), (120, 160), (160, 220)):
        (real, ours), = same[span]
        assert ours == pytest.approx(real, rel=0.03)
        (real, ours), = harder[span]
        assert 0.97 * real / 1.2 < ours < 0.92 * real


def test_one_driver_who_brakes_badly_does_not_move_the_result_and_few_cars_give_none(tmp_path):
    folder = logged(tmp_path, [stopping(40.0)] * 4 + [stopping(15.0)])
    (real, ours), = stops.stops("Monza", stopping(40.0), folder)[(200, 150)]
    assert ours == pytest.approx(real, rel=0.03)
    (tmp_path / "few").mkdir()
    assert not any(stops.stops("Monza", stopping(40.0), logged(tmp_path / "few", [stopping(40.0)] * 3)).values())


def test_without_laps_on_this_computer_there_is_no_stop(tmp_path):
    assert not any(stops.stops("Monza", stopping(40.0), tmp_path).values())


def test_the_best_braking_force_is_where_most_stops_agree():
    missed = {x: np.log([x / 0.74] * 9 + [x / 0.40]) for x in (0.62, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86)}
    assert best_brakes(missed) == pytest.approx(0.74, abs=0.02)
