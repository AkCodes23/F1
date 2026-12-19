"""Every effect of one car at once (sim/full.py), and what the telemetry panel shows of it."""
import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.full import all_effects
from f1sim.sim.telemetry import CORNERS, Telemetry
from f1sim.sim.weather import Weather
from f1sim.viewer.pages import pages


def full_car():
    sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=all_effects(Weather()))
    sim.fit(0, fuel=20, tyre_temp=90)
    sim.place(0, s=0.0)
    return sim


def test_single_wheels_pressures_and_engine_temperature_fill_the_channels_kept_for_them():
    modelled = {ch.name for ch in Telemetry(full_car()).channels if ch.modelled}
    wanted = {f"{kind}_{c}" for kind in ("tyre_temp", "tyre_wear", "tyre_pressure", "tyre_load", "kerb_strike") for c in CORNERS}
    assert wanted | {"engine_temp", "engine_protection"} <= modelled


def test_the_panel_has_a_page_for_the_wheels_only_if_they_are_simulated():
    titles = [p.title for p in pages(Telemetry(full_car()).channels)]
    plain = [p.title for p in pages(Telemetry(BatchSim(["Spielberg"], 1, "f1-2025", wearing=True)).channels)]
    assert "Wheels" in titles and "Wheels" not in plain


def test_the_full_car_laps_cleanly_with_every_reading_in_range():
    sim = full_car()
    driver, log = ExpertDriver(sim, margin=0.88), Telemetry(sim)
    for _ in range(int(80 / sim.dt)):
        sim.step(driver.act())
        log.record()
    table = log.table(0)
    assert sim.laps[0] >= 1 and not sim.off[0]
    assert 90 < np.min(table["engine_temp"]) and np.max(table["engine_temp"]) < 130
    for c in CORNERS:
        assert 10 < np.min(table[f"tyre_pressure_{c}"]) and np.max(table[f"tyre_pressure_{c}"]) < 35
        assert 0 <= np.min(table[f"tyre_load_{c}"]) and np.max(table[f"tyre_load_{c}"]) < 20
