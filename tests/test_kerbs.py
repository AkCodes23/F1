"""Kerbs by type and place (data/runoff/kerbs.json): one source for the wheels (sim/runoff.py) and the picture (track/kerb_mesh.py)."""
import json

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.runoff import RunOff
from f1sim.track.catalog import load_track
from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2
from f1sim.track.kerbs import FILE, STEP_M, bends, kerb_types, load_kerbs
from f1sim.track.mesh import LINE_LIFT_M, build_track_meshes
from f1sim.track.runoff import LEFT, RIGHT

EVERY = (*CIRCUITS, *WAITING)
BOOK = json.loads(FILE.read_text(encoding="utf8"))


@pytest.mark.parametrize("name", EVERY)
def test_every_circuit_has_kerbs_and_says_where_they_come_from(name):
    track, circuit = load_track_v2(name)[0], BOOK["circuits"][name]
    kerbs = load_kerbs(track)
    share = (kerbs.kind > 0).mean(axis=0)
    assert (0.03 < share).all() and (share < 0.6).all()
    assert ((kerbs.size > 0) == (kerbs.kind > 0)).all() and kerbs.size.max() == 1
    for entry in (circuit, *circuit["places"]):
        assert entry["mark"] and entry["source"]
    for place in circuit["places"]:
        assert 0 <= place["from"] < place["to"] <= track.length + 400


def test_heights_are_those_of_the_published_types():
    types = kerb_types()
    peak = {name: h[np.abs(h).argmax()] for name, h in zip(types.names, types.heights)}
    assert peak["negative_25"] == pytest.approx(-0.025, abs=0.003) and peak["negative_50"] == pytest.approx(-0.05, abs=0.004)
    assert peak["bevelled_50"] == pytest.approx(0.05) and peak["combination_120"] == pytest.approx(0.12, abs=0.01)
    assert peak["none"] == peak["painted"] == 0
    assert max(peak.values()) <= 0.12 + 1e-9


@pytest.mark.parametrize("name", EVERY)
def test_every_bend_has_its_kerb_inside_at_the_apex_and_outside_at_the_exit(name):
    track = load_track_v2(name)[0]
    kerbs, found = load_kerbs(track), bends(track)
    at = lambda s: int(np.abs((track.s - s + track.length / 2) % track.length - track.length / 2).argmin())
    assert len(found) >= 8
    assert np.mean([kerbs.kind[at(sharpest), inside] > 0 for _, sharpest, _, inside in found]) > 0.95
    assert np.mean([kerbs.kind[at(end + 5), 1 - inside] > 0 for _, _, end, inside in found]) > 0.9


def test_no_sausage_stands_where_they_were_taken_away():
    """Austin's were removed in 2022: racefans.net/2022/10/20."""
    kerbs, types = load_kerbs(load_track_v2("Austin")[0]), kerb_types()
    assert "sausage" not in {types.colours[k] for k in np.unique(kerbs.kind)}


def test_an_older_layout_keeps_its_kerbs():
    track = load_track("YasMarina")
    assert load_kerbs(track) is None
    kerbs = build_track_meshes(track)["kerbs"]
    assert len(kerbs.vertices) == 8 * (np.abs(track.curvature) > 1 / 150).sum()


@pytest.mark.parametrize("name", ("Monza", "Spielberg", "Jeddah"))
def test_the_picture_shows_the_heights_the_wheels_feel(name):
    sim = BatchSim([name], 1, "f1-2025-calibrated", effects=[RunOff()])
    sim.free_drive = True
    track, kerbs, types = sim.tracks[0], load_kerbs(sim.tracks[0]), kerb_types()
    mesh, half = build_track_meshes(track)["kerbs"], CARS["f1-2025-calibrated"].track_width / 2
    seen = 0
    for side in (LEFT, RIGHT):
        full = (kerbs.size[:, side] == 1) & (np.array([t.max() for t in types.heights])[kerbs.kind[:, side]] > 0.0299)  # 3 cm and more, the usual kerbs too
        for i in np.flatnonzero(full & np.roll(full, -1))[::7]:
            beyond = STEP_M * types.heights[kerbs.kind[i, side]].argmax() - 0.02
            edge, out = (track.left, track.normal) if side == LEFT else (track.right, -track.normal)
            spot = edge[i] + out[i] * beyond
            away = np.hypot(*(mesh.vertices[:, [0, 2]] - spot).T)
            drawn = mesh.vertices[away < 1.0, 1].max() - LINE_LIFT_M
            lateral = (track.w_left[i] + beyond - half) if side == LEFT else -(track.w_right[i] + beyond - half)
            sim.place(0, track.s[i] + 0.01, lateral, 0.0)
            sim.runoff.look(sim)
            rise = sim.runoff.rise[0, 0 if side == LEFT else 1]
            assert 0 < rise <= drawn + 1e-6
            seen += 1
    assert seen > 3
