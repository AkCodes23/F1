"""Race drivers plan with the downforce and drag that today's air gives."""
import numpy as np
import pytest

from f1sim.race import drivers
from f1sim.race.conduct import RacingDrivers
from f1sim.race.full_race import full_race
from f1sim.race.realism import GRAND_PRIX
from f1sim.race.red_flag import race_control
from f1sim.sim.hands import in_this_air
from f1sim.sim.weather import Weather


def weekend_plan(air_temp: float) -> tuple[np.ndarray, object]:
    race = full_race("Spielberg", 2, 3, weather=Weather(air_temp=air_temp, altitude=1.0), realism=GRAND_PRIX)
    first, speeds, _ = RacingDrivers(race, race_control(race), fast=True).expert.own
    return speeds[0, first[0]], race.sim


def test_in_a_team_weekend_thinner_air_means_slower_fast_bends_and_a_higher_top_speed():
    cold, sim = weekend_plan(15.0)
    warm, warm_sim = weekend_plan(27.0)
    assert sim.car == warm_sim.car  # only the air differs, by 4%
    bends = (cold < np.roll(cold, 1)) & (cold <= np.roll(cold, -1)) & (cold > 45.0) & (cold < 65.0)
    assert bends.any() and (warm[bends] < cold[bends]).all()
    assert warm.max() > cold.max()
    assert in_this_air(warm_sim) != warm_sim.car
    assert in_this_air(warm_sim, drivers.LINE_AIR_STEP) == warm_sim.car  # near enough to share the racing line


@pytest.mark.parametrize("car, share", [("f1-2025-calibrated", 0.75), ("f1-2025", 1.0)])
def test_in_mexico_city_the_corrected_car_is_planned_with_three_quarters_of_its_downforce(monkeypatch, car, share):
    class Asked(Exception):
        pass

    def paths_for(name, planned, *rest):
        raise Asked(planned.lift_area)

    monkeypatch.setattr(drivers, "paths_for", paths_for)
    race = full_race("MexicoCity", 2, 3, car, weather=Weather(altitude=2240.0))
    with pytest.raises(Asked) as asked:
        drivers.RaceDrivers(race)
    assert asked.value.args[0] == pytest.approx(share * race.sim.car.lift_area)
