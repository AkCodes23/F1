"""Drivers with good and bad laps, small mistakes and fatigue."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.form import LATE_S, WIDE_S, Form, FormParams
from f1sim.race.full_race import full_race
from f1sim.race.realism import NOTHING, Realism


def driven(laps=3, realism=Realism(form=True), who=None, **params):
    """One car alone. Returns the race, its drivers, its lap times, and whether it ever left the road."""
    race = full_race("Spielberg", 1, laps, realism=realism)
    race.pits.own_call[:] = True
    control = RaceControl(race)
    drivers = RacingDrivers(race, control, pace=np.array([0.95]), fast=True)
    if realism.form:
        drivers.form = Form(drivers, np.ones(1, dtype=bool) if who is None else who, FormParams(**params))
    times, off = [], False
    while not race.finished:
        done = race.sim.laps[0]
        race.step(drivers.act())
        control.update()
        off |= bool(race.sim.off[0])
        if race.sim.laps[0] > done:
            times.append(float(race.sim.last_lap[0]))
    return race, drivers, np.array(times), off


def test_a_mistake_costs_time_but_not_the_road_or_the_race():
    race, drivers, times, off = driven(mistakes_per_lap=1.0, spread=0.0)
    plain = driven(realism=NOTHING)[2]
    assert drivers.form.mistakes[0] >= 1 and times[1:].sum() > plain[1:].sum() + 0.05
    assert times[1:].sum() < plain[1:].sum() + 2.5 * drivers.form.mistakes[0]
    assert not off and not race.out.any() and drivers.control.warnings[0] == 0


def test_a_trained_model_has_no_bad_days():
    _, drivers, *_ = driven(laps=2, who=np.zeros(1, dtype=bool), mistakes_per_lap=1.0)
    assert (drivers.form.grip == 1).all() and drivers.form.mistakes[0] == 0


def test_heat_and_time_tire_a_driver():
    race = full_race("Spielberg", 2, 5, realism=Realism(form=True))
    form = RacingDrivers(race, RaceControl(race)).form
    sky = form._drivers._sky
    fresh = form.tired()
    race.t = 5400.0
    sky.weather = replace(sky.weather, air_temp=20.0)
    cool = form.tired()
    sky.weather = replace(sky.weather, air_temp=35.0)
    assert fresh == cool == 0 and form.tired() == pytest.approx(0.5)


def test_running_wide_begins_and_ends_on_the_line_without_a_jump():
    race = full_race("Spielberg", 2, 5, realism=Realism(form=True))
    form = RacingDrivers(race, RaceControl(race)).form
    form._side[:] = -1.0
    places = []
    for t in np.arange(LATE_S - 0.05, LATE_S + WIDE_S + 0.1, 0.01):
        form._since[:] = t
        places.append(form.aside()[:, 0])
    place, rate, _ = np.array(places).T
    assert place.min() == pytest.approx(-form.params.wide_m, abs=0.01) and place[0] == place[-1] == 0
    np.testing.assert_allclose(np.gradient(place, 0.01)[1:-1], rate[1:-1], atol=0.03)


def test_impossible_forms_are_refused():
    for wrong in ({"spread": -0.1}, {"late": 0.5}, {"mistakes_per_lap": 3.0}, {"wide_m": np.nan}):
        with pytest.raises(ValueError):
            FormParams(**wrong)
