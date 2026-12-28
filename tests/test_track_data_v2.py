"""Checks on the current circuit layouts, their heights, banking and DRS zones (data/tracks_v2)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from f1sim.track.catalog import CIRCUITS as OLD, load_track as load_old
from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2
from f1sim.track.mesh import find_crossings
from f1sim.track.model import Track

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference"
REBUILT = {"YasMarina", "Melbourne", "Catalunya", "Monaco", "Singapore", "Jeddah", "Baku", "Imola", "Lusail", "Miami", "LasVegas",
           "Zandvoort"}
# Highest minus lowest point in metres, formula1.com "Highs and lows"; Zandvoort from Wikipedia, Lusail from oversteer48.com.
# No reliable figure for Jeddah, Imola, Miami and Las Vegas
PUBLISHED_HEIGHT = {"Spa": 102.2, "Spielberg": 63.5, "Monaco": 42, "Suzuka": 40.4, "Budapest": 34.7, "Austin": 30.9,
                    "Catalunya": 29.6, "Baku": 26.8, "Sakhir": 16.9, "Monza": 12.8, "Silverstone": 11.3,
                    "YasMarina": 10.7, "Singapore": 5.3, "Montreal": 5.2, "Melbourne": 2.6,
                    "Shanghai": 7.4, "SaoPaulo": 43, "MexicoCity": 2.8, "Zandvoort": 8.9, "Lusail": 4.2}


def slope(track, z):
    return np.diff(np.append(z, z[0])) / np.diff(np.append(track.s, track.length))


@pytest.fixture(scope="module", params=sorted(CIRCUITS | WAITING))
def loaded(request):
    return load_track_v2(request.param)


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("build_tracks", ROOT / "tools" / "build_tracks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_circuits_of_2025():
    assert set(CIRCUITS) | set(WAITING) == set(OLD) | {"Monaco", "Singapore", "Jeddah", "Baku"} | set(FIA_OPENS)
    assert len(CIRCUITS) == 23 and set(WAITING) == {"LasVegas"}  # its width is a guess


def test_unknown_circuit_is_rejected():
    with pytest.raises(KeyError, match="Monaco"):
        load_track_v2("Nowhere")


def test_length_is_within_one_percent_of_official(loaded):
    track = loaded[0]
    assert abs(track.length / (CIRCUITS | WAITING)[track.name].official_length_m - 1) < 0.01


def test_arrays_match_the_stations_and_are_finite(loaded):
    track, z, banking = loaded
    for values in (z, banking):
        assert values.shape == track.s.shape and np.isfinite(values).all()


@pytest.mark.parametrize("name", sorted(set(OLD) - REBUILT))
def test_unchanged_layouts_keep_the_old_road(name):
    new, old = load_track_v2(name)[0], load_old(name)
    assert np.allclose(new.centre, old.centre) and np.allclose(new.w_left, old.w_left)


@pytest.mark.parametrize("name", ["Shanghai", "SaoPaulo"])
def test_later_tumftm_circuits_are_unchanged(name):
    drawn = np.loadtxt(ROOT / "data" / "tracks" / f"{name}.csv", delimiter=",", comments="#")
    built = np.loadtxt(ROOT / "data" / "tracks_v2" / f"{name}.csv", delimiter=",", comments="#")
    assert np.allclose(drawn, built[:, :4], atol=1e-6)


def test_mexico_city_is_the_tumftm_road_from_another_start_line():
    """TUMFTM begins at the line where the race starts; the timing line is over 200 m before it."""
    drawn = np.loadtxt(ROOT / "data" / "tracks" / "MexicoCity.csv", delimiter=",", comments="#")
    track, _, _ = load_track_v2("MexicoCity")
    original = Track.from_centreline("drawn", drawn[:, :2], drawn[:, 2], drawn[:, 3])
    first_bend = [t.s[np.argmax(np.abs(t.curvature) > 1 / 100)] for t in (track, original)]
    assert 200 < first_bend[0] - first_bend[1] < 250
    assert track.length == pytest.approx(original.length, abs=1)
    assert track.w_left.mean() == pytest.approx(original.w_left.mean(), abs=0.05)


def test_edges_never_fold_back(loaded):
    track = loaded[0]
    for edge in (track.left, track.right):
        step = np.roll(edge, -1, axis=0) - edge
        assert (np.einsum("ij,ij->i", step, track.tangent) > 0).all()


def test_only_suzuka_crosses_itself_and_the_bridge_has_height(loaded):
    track, z, _ = loaded
    crossings = find_crossings(track)
    assert len(crossings) == (1 if track.name == "Suzuka" else 0)
    for lower, upper in crossings:
        assert 5 < np.interp(upper, track.s, z) - np.interp(lower, track.s, z) < 8


@pytest.mark.parametrize("name", sorted(REBUILT))
def test_tightest_corner_of_the_rebuilt_layouts_is_drivable(name):
    track = load_track_v2(name)[0]
    assert 8 < 1 / np.abs(track.curvature).max() < 45


def test_height_range_agrees_with_the_published_figure(loaded):
    track, z, _ = loaded
    if track.name in PUBLISHED_HEIGHT:
        expected = PUBLISHED_HEIGHT[track.name]
        assert abs(np.ptp(z) - expected) < max(1.5, 0.05 * expected)


def test_gradient_is_physical_and_continuous_over_the_line(loaded):
    track, z, _ = loaded
    gradient = slope(track, z)
    assert np.abs(gradient).max() < (0.20 if track.name == "Spa" else 0.14)
    assert np.abs(np.diff(np.append(gradient, gradient[0]))).max() < 0.02


def test_banking_only_where_published_or_surveyed_and_outside_edge_is_higher(loaded):
    track, _, banking = loaded
    peak = {"Jeddah": 12.0, "YasMarina": 5.0, "Zandvoort": 15.7}.get(track.name, 0.0)
    assert np.abs(banking).max() == pytest.approx(peak, abs=0.1)
    banked = np.abs(banking) > 0.5 * peak if peak else np.zeros(len(banking), bool)
    assert (np.sign(banking[banked]) == -np.sign(track.curvature[banked])).mean() > 0.9 if peak else True


def test_zandvoort_is_banked_as_the_survey_says():
    """AHN, 0.5 m: the last bend 17 degrees and turn 3 on average 10, both less the 1.3 of any road."""
    track, _, banking = load_track_v2("Zandvoort")
    hugenholtz, last = (track.s > 780) & (track.s < 930), (track.s > 3640) & (track.s < 3870)
    assert -10 < banking[hugenholtz].min() < -7 and track.curvature[hugenholtz].mean() > 0
    assert 14 < banking[last].max() < 17 and track.curvature[last].mean() < 0
    bends = (np.abs(track.curvature) > 1 / 300) & (np.abs(banking) > 1)
    assert bends.mean() > 0.2 and (np.sign(banking[bends]) == -np.sign(track.curvature[bends])).mean() > 0.95


# Where the FIA circuit maps of 2025 let drivers open DRS: metres after a bend, turned into distance on our road
# by hand from where each bend lies there, so they check the zones to about the length of a bend's exit
FIA_OPENS = {"Shanghai": (3959, 5276), "MexicoCity": (186, 1463, 3171), "SaoPaulo": (788, 3847), "Imola": (4889,),
             "Lusail": (5361,), "Miami": (2274, 4174, 5328), "LasVegas": (760, 4346), "Zandvoort": (2646, 3624)}


@pytest.mark.parametrize("name", sorted(FIA_OPENS))
def test_drs_opens_where_the_fia_map_says(name):
    zones = (CIRCUITS | WAITING)[name].drs_zones
    assert len(zones) == len(FIA_OPENS[name])
    assert all(abs(start - fia) < 50 for (start, _), fia in zip(zones, FIA_OPENS[name]))


def test_drs_zones_are_on_the_lap_and_on_straight_road(loaded):
    track = loaded[0]
    zones = (CIRCUITS | WAITING)[track.name].drs_zones
    assert 1 <= len(zones) <= 4
    for start, end in zones:
        assert 0 <= start < track.length and 0 <= end < track.length
        length = (end - start) % track.length
        assert 150 < length < 2300
        inside = (track.s - start) % track.length < length
        assert np.median(np.abs(track.curvature[inside])) < 1 / 350  # Jeddah opens DRS in long bends


@pytest.mark.skipif(not (REFERENCE / "laps.json").exists(), reason="reference laps are not on this computer")
def test_lap_times_match_the_reference_file():
    laps = json.loads((REFERENCE / "laps.json").read_text())
    for name, circuit in (CIRCUITS | WAITING).items():
        assert (circuit.fastest_lap_s, circuit.fastest_lap_year) == (laps[name]["lap_s"], laps[name]["year"])


@pytest.mark.skipif(not (REFERENCE / "laps.json").exists(), reason="reference laps are not on this computer")
def test_real_driven_line_stays_on_the_road(loaded, builder):
    track = loaded[0]
    over = builder.metres_outside(track, builder.read_lap(track.name))
    # Edges come from maps, never from this line: the feed snaps every car to one rough line per circuit, which leaves measured
    # roads too for up to 6% of the lap. Where half the lap has only a 9 m figure (Singapore) it leaves the road a little more.
    allowed = 0.08 if track.name in REBUILT else 0.06
    assert (over > 2.0).mean() <= allowed, f"{(over > 2).sum()} samples, worst {over.max():.1f} m"
