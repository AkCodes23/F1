"""The table of published facts is complete where it claims to be and leaves its gaps visible."""
from dataclasses import replace

import pytest

from f1sim.sim.weather import Weather
from f1sim.track.catalog_v2 import CIRCUITS, WAITING
from f1sim.track.facts import FACTS, CornerFact, Source


def test_every_circuit_has_an_altitude_that_the_weather_accepts():
    assert set(FACTS) == set(CIRCUITS) | set(WAITING)
    air = {name: Weather(altitude=f.altitude_m).density for name, f in FACTS.items()}
    assert min(air, key=air.get) == "MexicoCity" and max(air, key=air.get) == "Baku"
    assert air["Spielberg"] / air["Baku"] == pytest.approx(0.92, abs=0.01)
    assert air["MexicoCity"] / air["Baku"] == pytest.approx(0.76, abs=0.02)


def test_every_fact_has_a_web_address_and_estimates_are_marked():
    for name, f in FACTS.items():
        assert (f.altitude_source is None) == (f.altitude_of == "estimate"), name
        assert f.altitude_error_m > 0
        sources = [f.altitude_source, f.pit_loss_source, *(c.source for c in f.corners)]
        assert all(s.url.startswith("https://") for s in sources if s), name
        assert f.pit_visit_s is None or (15 < f.pit_visit_s < 30 and f.pit_race in f.pit_source)


def test_gaps_stay_gaps():
    assert all(FACTS[name].pit_visit_s is None and not FACTS[name].corners 
               for name in ("Shanghai", "MexicoCity", "SaoPaulo", "Imola", "Lusail", "Miami", "LasVegas", "Zandvoort"))
    assert FACTS["Melbourne"].pit_visit_s is None and FACTS["Melbourne"].pit_source is None


@pytest.mark.parametrize("change", [dict(altitude_of="guess"), dict(altitude_source=None), dict(altitude_m=float("nan")),
                                    dict(pit_race=None)])
def test_a_fact_that_contradicts_itself_is_refused(change):
    with pytest.raises(ValueError):
        replace(FACTS["Monza"], **change)


@pytest.mark.parametrize("kind", ["banking", "width", "colour"])
def test_a_corner_needs_a_known_kind_and_a_value(kind):
    with pytest.raises(ValueError):
        CornerFact(kind, "turn 1", "text", Source("https://example.org"))
