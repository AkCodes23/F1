"""The timing board: gaps in seconds at the same place of the road, and what each row says about a car."""
from types import SimpleNamespace as Some

import numpy as np
import pytest

from f1sim.race.starts import Starts
from f1sim.race.time_gaps import TimeGaps
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.timing import COLUMNS, NEXT_COLUMN, cell, rows_of

DT = 0.05


def driven(*speeds_and_starts, seconds=60.0, change=None):
    """TimeGaps after cars drove at constant speeds; `change`: (at s, new speeds)."""
    speed = np.array([s for s, _ in speeds_and_starts], dtype=float)
    distance, t = np.array([d for _, d in speeds_and_starts], dtype=float), 0.0
    gaps = TimeGaps(distance, laps_m=20000.0)
    for _ in range(round(seconds / DT)):
        if change and t >= change[0]:
            speed = np.array(change[1], dtype=float)
        distance, t = distance + speed * DT, t + DT
        gaps.update(distance, t)
    return gaps


def test_a_gap_is_the_time_between_two_cars_at_the_same_place():
    gaps = driven((50, 0), (50, -60))
    assert gaps.between(1, 0) == pytest.approx(1.2, abs=0.002)
    assert np.isnan(gaps.between(0, 1))  # the car in front has no gap to the one behind


def test_the_gap_does_not_jump_when_the_car_behind_slows_for_a_corner():
    """Metres over its own speed would double here."""
    gaps = driven((50, 0), (50, -60), seconds=40.1, change=(40.0, (50, 25)))
    assert gaps.between(1, 0) == pytest.approx(1.2, abs=0.05)


def test_a_closing_car_is_told_by_the_seconds_it_gained_over_the_last_kilometre():
    gaps = driven((50, 0), (52, -300))
    assert gaps.change(1, 0) == pytest.approx(1000 / 52 - 1000 / 50, abs=0.01)
    assert np.isnan(driven((50, 0), (52, -300), seconds=8.0).change(1, 0))


def test_a_car_put_back_on_the_lane_does_not_break_the_clock():
    gaps = TimeGaps(np.array([0.0, -30.0]), laps_m=5000.0)
    for k, distance in enumerate([(200, 170), (195, 165), (260, 230)], 1):
        gaps.update(np.array(distance, dtype=float), float(k))
    assert gaps.between(1, 0) == pytest.approx(1 + 35 / 65)  # it reached 200 m in the third second


def test_the_board_tells_the_gap_to_the_car_ahead_laps_tyres_and_places():
    session = RaceSession("Spielberg", cars=4, laps=3)
    for _ in range(int(25 / session.sim.dt)):
        session.step()
    rows = session.tower()
    assert rows[0].ahead == "leader" and all(row.ahead.startswith("+") for row in rows[1:])
    leader = sum(float(row.ahead) for row in rows[1:])
    assert float(rows[-1].gap.removesuffix(" s")) == pytest.approx(leader, abs=0.15)
    assert all(row.age >= 0 and row.penalty == "" and row.flat == () for row in rows)
    assert all(row.last == "-" and not row.fastest for row in rows)
    session.sim.last_lap[:], session.race.best_lap[:] = (70.0, 69.0, 71.0, 72.0), (70.0, 68.5, 71.0, np.nan)
    by_car = {row.car: row for row in session.tower()}
    assert by_car[1].last == "1:09.000" and by_car[1].best == "1:08.500" and by_car[1].fastest
    assert not by_car[0].fastest


def test_nobody_has_a_gap_before_the_lights_go_out():
    session = RaceSession("Spielberg", cars=4, laps=3)
    session.race.starts = Starts(session.race)
    session.race.starts.begin()
    assert {(row.gap, row.ahead) for row in session.tower()} == {("-", "-")}
    while session.race.starts.waiting:
        session.step()
    assert "-" not in {row.ahead for row in session.tower()}


def test_the_heading_is_clicked_through_every_column():
    seen, view = [], "interval"
    for _ in COLUMNS:
        seen.append(view)
        view = NEXT_COLUMN[view]
    assert sorted(seen) == sorted(COLUMNS) and view == "interval"
    row = rows_of(Some(tower=lambda: [Some(
        car=0, place=2, number=1, code="AAA", name="A", gap="+9.0 s", tyre="soft", stops=1, status="racing", ahead="+0.812",
        last="1:10.000", best="1:09.000", age=4, fastest=False, drs=True)]))[0]
    assert [cell(row, view) for view in seen] == ["+0.812", "+9.0", "1:10.000", "1:09.000", "4 / 1"]
    assert cell(row._replace(status="pit"), "interval") == "IN PIT" and cell(row._replace(status="out"), "last") == "OUT"
