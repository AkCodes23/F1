"""Time lost or won against the best and the last time, section by section: race/sections.py."""
import numpy as np
import pytest

from f1sim.race.sections import Sections

DT = 0.05


def lap_after_lap(sections, speeds, length=1000.0, row=0, start=0.0, track=0):
    """One car at a constant speed per lap. Returns (metres driven, share to best, share to last) at each finished section."""
    out, t, at = [], 0.0, start
    for speed in speeds:
        goal = at + length
        while at < goal - 1e-9:
            at, t = at + speed * DT, t + DT
            done = sections.update(np.array([t]), np.array([at % length]), np.array([speed]), np.array([track]), np.array([row]))
            if done[0]:
                out.append((at, sections.to_best[0], sections.to_last[0]))
    return out


def test_a_slower_lap_shows_the_share_of_time_lost_to_the_best_and_to_the_last():
    seen = lap_after_lap(Sections(1, [1000.0], 1), [50.0, 40.0, 45.0])
    second = [x for x in seen if 1300 < x[0] < 1900]
    third = [x for x in seen if 2300 < x[0] < 2900]
    assert len(second) >= 2 and len(third) >= 2
    for _, to_best, to_last in second:
        assert to_best == pytest.approx(0.25, abs=0.01) and to_last == pytest.approx(0.25, abs=0.01)
    for _, to_best, to_last in third:
        assert to_best == pytest.approx(50 / 45 - 1, abs=0.01) and to_last == pytest.approx(40 / 45 - 1, abs=0.01)


def test_the_first_lap_has_nothing_to_compare_with():
    assert all(b == 0 and l == 0 for _, b, l in lap_after_lap(Sections(1, [1000.0], 1), [50.0]))


def test_a_car_put_down_half_way_through_a_section_is_not_timed_there():
    sections = Sections(1, [1000.0], 1)
    lap_after_lap(sections, [50.0])
    sections.restart(0)
    first = lap_after_lap(sections, [10.0], start=350.0)[0]
    assert first[0] > 500 and first[1] > 1.0  # the part of a section before it was left out


def test_cars_that_share_a_row_compare_with_each_other():
    sections = Sections(2, [1000.0], 1)
    for k in range(1, 300):
        s = np.array([50.0, 40.0]) * k * DT
        sections.update(np.full(2, k * DT), s, np.array([50.0, 40.0]), np.zeros(2, int), np.zeros(2, int))
    assert sections.to_best[0] == 0 and sections.to_best[1] == pytest.approx(0.25, abs=0.01)


def test_circuits_of_different_length_have_their_own_sections():
    sections = Sections(1, [1000.0, 3000.0], 2)
    short = lap_after_lap(sections, [50.0, 50.0], 1000.0, row=0, track=0)
    sections.restart(0)
    long = lap_after_lap(sections, [50.0, 50.0], 3000.0, row=1, track=1)
    assert len(long) > 2 * len(short)
    assert all(abs(b) < 0.01 for _, b, _ in short + long)
