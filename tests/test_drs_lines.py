"""The real DRS detection lines of 2025 (race/drs_lines.py)."""
import pytest

from f1sim.car.params import CARS
from f1sim.race.drs_lines import DETECTION_2025
from f1sim.race.full_race import full_race
from f1sim.race.race import _zones
from f1sim.track.road import load_road


@pytest.mark.parametrize("track", DETECTION_2025)
def test_every_zone_has_a_line_shortly_before_it(track):
    road = load_road(track, CARS["f1-2025-calibrated"])
    zones, length = _zones(road.drs, road.track), road.track.length
    assert len(zones) == len(DETECTION_2025[track])
    for (start, _), line in zip(zones, DETECTION_2025[track]):
        assert 40 < (start - line) % length < 2000


def eligible_after(car: str, line: float) -> bool:
    race = full_race("Monza", 2, 5, car)
    race.laps_done[:] = 2
    lap = 2 * race.sim.tracks[0].length
    for c, behind in ((0, 0.0), (1, 40.0)):     # 0.6 s
        race.place(c, distance=lap + line - 5 - behind, lateral=0.0, speed=70.0)
    for _ in range(40):
        race.step([[0.0, 0.5]] * 2)
    return bool(race.eligible[1].any())


def test_the_corrected_car_is_measured_at_the_real_line_and_the_older_one_where_it_was():
    line = DETECTION_2025["Monza"][0]   # 95 m before turn 7 is the other; this one is after turn 11
    assert eligible_after("f1-2025-calibrated", line)
    assert not eligible_after("f1-2025", line)
