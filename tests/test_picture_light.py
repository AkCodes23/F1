"""Where the light of a circuit comes from: the hour of its race, floodlights, clouds, and the quality setting."""
from datetime import datetime, timezone

import numpy as np
import pytest

from f1sim.track.road import load_road
from f1sim.viewer import floodlights, quality
from f1sim.viewer.look import look_of, overcast
from f1sim.viewer.race_day import RACES, RaceDay, sun_at
from f1sim.viewer.themes import THEMES


def test_the_sun_stands_where_almanacs_say():
    """[P] noon at the equinox on the equator: overhead; Greenwich at midsummer noon: 90 - 51.5 + 23.4 degrees, in the south."""
    high, _ = sun_at(RaceDay(0.0, 0.0, None), datetime(2025, 3, 20, 12, 7, tzinfo=timezone.utc))
    assert high > 88.5
    high, way = sun_at(RaceDay(51.5, 0.0, None), datetime(2025, 6, 21, 12, 2, tzinfo=timezone.utc))
    assert high == pytest.approx(61.9, abs=0.6) and way == pytest.approx(180, abs=2)
    _, way = sun_at(RaceDay(51.5, 0.0, None), datetime(2025, 6, 21, 17, 0, tzinfo=timezone.utc))
    assert 240 < way < 300       # in the west in the evening


def test_night_races_are_dark_and_floodlit_and_the_others_are_not():
    night = {name for name in RACES if look_of(name).night}
    assert night == {"Sakhir", "Jeddah", "Singapore", "LasVegas", "Lusail"}
    dusk = look_of("YasMarina")
    assert 0 < dusk.floodlit <= 0.5 and dusk.elevation < 6
    assert all(look_of(n).floodlit == 0 for n in RACES if n not in night | {"YasMarina"})
    for name in night:
        assert max(look_of(name).zenith) < 0.1 and look_of(name).sky[0] < 0.1 < look_of("Spielberg").sky[0]


def test_every_circuit_has_light():
    for name in THEMES:
        look = look_of(name)
        assert np.linalg.norm(look.sun_way) == pytest.approx(1, abs=1e-6) and look.sun_way[1] > 0.1 and min(look.sun) > 0


def test_clouds_take_the_sun_but_not_the_floodlights():
    day, night = look_of("Spielberg"), look_of("Singapore")
    assert overcast(day, 1.0).sun[0] < 0.1 * day.sun[0] and overcast(day, 1.0).sky[0] > day.sky[0]
    assert overcast(night, 1.0).sun == night.sun and overcast(day, 0.0) == day


@pytest.fixture(scope="module")
def singapore():
    from f1sim.car.params import CARS
    from f1sim.viewer.landscape import build_landscape
    track = load_road("Singapore", CARS["f1-2025"]).track
    return track, build_landscape(track, "Singapore")


def test_masts_stand_beside_the_road_only_where_it_is_dark(singapore):
    from f1sim.viewer.landscape import build_landscape
    track, parts = singapore
    feet = parts["masts"].mesh.vertices[:, [0, 2]]
    away = np.array([np.hypot(*(track.centre - f).T).min() for f in feet[::9]])
    assert len(parts["lamps"].mesh.vertices) and away.min() > 4
    from f1sim.car.params import CARS
    day = build_landscape(load_road("Spielberg", CARS["f1-2025"]).track, "Spielberg")
    assert not len(day["masts"].mesh.vertices) and not len(day["lamps"].mesh.vertices)


def test_floodlight_reaches_the_road_and_fades_beside_it(singapore):
    from f1sim.viewer.scene_light import flood_reach
    track, parts = singapore
    lamps = parts["lamps"].mesh.vertices[::16, [0, 2]]
    on_road = flood_reach(track, track.centre[::20], lamps)
    low, high = track.centre.min(axis=0) - 110, track.centre.max(axis=0) + 110
    assert on_road.min() > 0.4 and on_road.max() <= 1 and flood_reach(track, np.array([low, high]), lamps).max() < 0.1


def test_pools_are_brightest_under_the_lamps():
    heads = np.array([[0.0, 0.0], [100.0, 0.0]])
    made = floodlights.pools(heads, np.array([[0.0, 0.0], [10.0, 0.0], [50.0, 0.0]]))
    assert made[0] == 1 and made[0] > made[1] > made[2]


def test_a_lower_quality_never_asks_for_more():
    low, medium, high = (quality.LEVELS[n] for n in ("low", "medium", "high"))
    for name in ("materials", "car_shadows", "sun_shadows", "samples", "car_detail", "trees", "particles"):
        assert getattr(low, name) <= getattr(medium, name) <= getattr(high, name), name
    assert low.samples == low.car_shadows == low.sun_shadows == 0 and not low.glow


def test_the_quality_key_goes_round_and_a_wrong_name_is_refused():
    seen, name = [], quality.STANDARD
    for _ in quality.LEVELS:
        seen.append(name)
        name = quality.after(name)
    assert name == quality.STANDARD and set(seen) == set(quality.LEVELS)
    with pytest.raises(ValueError, match="medium"):
        quality.choose("best")
    with pytest.raises(ValueError, match="power of two"):
        quality.Quality("odd", 1, 1000, 0, 0, False, 1.0, 1.0, 10)
