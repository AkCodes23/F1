"""The ground beside the road as data/runoff has it, and what stands further away."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from f1sim.car.params import CARS
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.track.road import load_road
from f1sim.track.runoff import NAMES, load_runoff
from f1sim.viewer.landscape import build_landscape
from f1sim.viewer.pit_area import graded, pit_area
from f1sim.viewer.runoff_ground import COLOURS, INSIDE, runoff_ground, settled
from f1sim.viewer.terrain import Terrain
from f1sim.viewer.themes import THEMES

CAR = CARS["f1-2025"]
REACH_M = 16.0


def beyond(track, points):
    """Metres from the nearest edge of the road, on the side of each point."""
    i = cKDTree(track.centre).query(points)[1]
    lateral = ((points - track.centre[i]) * track.normal[i]).sum(axis=1)
    return np.abs(lateral) - np.where(lateral > 0, track.w_left[i], track.w_right[i])


@pytest.fixture(scope="module", params=sorted(CIRCUITS))
def ground(request):
    road = load_road(request.param, CAR)
    return road, pit_area(road.track), runoff_ground(road.track, REACH_M, pit_area(road.track))


def test_run_off_lies_beside_the_road_and_never_on_it_or_in_the_pits(ground):
    road, area, mesh = ground
    assert len(mesh.triangles) and mesh.triangles.max() < len(mesh.vertices) == len(mesh.colors)
    middle = mesh.vertices[mesh.triangles].mean(axis=1)[:, [0, 2]]
    away = beyond(road.track, middle)
    assert away.min() > -0.3 and away.max() < REACH_M + 4.5  # the width of the nearest station is not quite that of the place,
    # 16 m out least of all where the road gets wider (Yas Marina, turn 5: from 12 to 20 m)
    assert area is None or not area.covers(middle, inner=0.3).any()


def test_its_colours_are_those_of_the_surfaces_in_the_data():
    track = load_road("Imola", CAR).track
    mesh, beside = runoff_ground(track, REACH_M, None), load_runoff(track)
    until = np.minimum(beside.until[:, 0], REACH_M)
    k = int(np.flatnonzero((beside.surface[:, 0, 2] == NAMES.index("gravel")) & (until[:, 2] - until[:, 1] > 5))[10])
    spot = track.left[k] + track.normal[k] * (beside.until[k, 0, 1] + 2)
    middle = mesh.vertices[mesh.triangles].mean(axis=1)[:, [0, 2]]
    near = np.hypot(*(middle - spot).T).argmin()
    assert np.allclose(mesh.colors[mesh.triangles[near, 0], :3], COLOURS["gravel"])


@pytest.mark.parametrize("name", ["Imola", "SaoPaulo"])
def test_the_ground_does_not_show_through_also_on_a_slope(name):
    road = load_road(name, CAR)
    area = pit_area(road.track)
    terrain = graded(Terrain(road, (0.3, 0.5, 0.2)), area, road)
    mesh = settled(terrain.raised(runoff_ground(road.track, REACH_M, area)), terrain.at)
    spots = np.einsum("kc,ncx->nkx", INSIDE, mesh.vertices.reshape(-1, 4, 3)).reshape(-1, 3)
    over = spots[:, 1] - terrain.at(spots[:, [0, 2]])
    assert over.min() > 0 and np.median(over) < 0.06 and np.percentile(over, 99) < 0.4


def test_the_inside_of_a_bend_is_paved_up_to_where_both_sides_meet():
    """A circuit with asphalt everywhere: what lies within 5 m of the road, and off the pits, is paved."""
    track = load_road("Miami", CAR).track
    mesh, area = runoff_ground(track, REACH_M, pit_area(track)), pit_area(track)
    spots = np.vstack([edge + way * out * 5.0 for edge, out, way in ((track.left, track.normal, 1), (track.right, track.normal, -1))])
    spots = spots[(beyond(track, spots) > 1.0) & ~area.covers(spots, margin=6.0)]
    middle = mesh.vertices[mesh.triangles].mean(axis=1)[:, [0, 2]]
    assert (cKDTree(middle).query(spots)[0] < 6.0).mean() > 0.97


def test_a_road_without_data_has_no_run_off(monkeypatch):
    monkeypatch.setattr("f1sim.viewer.runoff_ground.load_runoff", lambda track: None)
    assert not len(runoff_ground(load_road("Imola", CAR).track, REACH_M, None).vertices)


@pytest.mark.parametrize("name", [name for name, theme in THEMES.items() if (theme.mounds or theme.arena) and name in CIRCUITS])
def test_landmarks_stand_well_clear_of_the_road(name):
    track = load_road(name, CAR).track
    part = build_landscape(track, name)["landmarks"]
    assert len(part.mesh.vertices) == len(part.foot) and np.isfinite(part.mesh.vertices).all()
    assert beyond(track, part.mesh.vertices[:, [0, 2]]).min() > 15
