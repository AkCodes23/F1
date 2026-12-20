"""Scenery is decoration, but it must never stand on the road."""
import numpy as np
import pytest

from f1sim.track import catalog_v2
from f1sim.track.catalog import CIRCUITS, load_track
from f1sim.viewer.landscape import THEMES, build_landscape

SOLID = ("trees", "stands", "pits", "walls", "roofs", "barriers", "fences", "boards")


@pytest.fixture(scope="module", params=sorted({*CIRCUITS, *catalog_v2.CIRCUITS}))
def scene(request):
    track = load_track(request.param) if request.param in CIRCUITS else catalog_v2.load_track_v2(request.param)[0]
    return track, build_landscape(track, request.param)


def test_every_circuit_has_a_theme():
    assert set(THEMES) == set(CIRCUITS) | set(catalog_v2.CIRCUITS) | set(catalog_v2.WAITING)


@pytest.mark.parametrize("name", SOLID)
def test_solid_objects_keep_clear_of_every_piece_of_road(scene, name):
    track, parts = scene
    ground = parts[name].mesh.vertices[::7, [0, 2]]
    for chunk in np.array_split(ground, max(1, len(ground) // 2000)):
        distance = np.hypot(*(chunk[:, None] - track.centre[None]).transpose(2, 0, 1))
        i = distance.argmin(axis=1)
        on_left = ((chunk - track.centre[i]) * track.normal[i]).sum(axis=1) > 0
        half_width = np.where(on_left, track.w_left[i], track.w_right[i])
        assert (distance.min(axis=1) > half_width + 1).all()


def test_scene_is_populated_and_meshes_are_valid(scene):
    _, parts = scene
    for name in SOLID:
        assert len(parts[name].mesh.vertices), name
    for name, part in parts.items():
        mesh = part.mesh
        assert np.isfinite(mesh.vertices).all(), name
        assert len(mesh.colors) == len(mesh.vertices), name
        assert mesh.triangles.max(initial=-1) < len(mesh.vertices), name
        assert part.uvs is None or len(part.uvs) == len(mesh.vertices), name


def test_scenery_is_the_same_every_time():
    track = load_track("Spa")
    first, second = build_landscape(track, "Spa"), build_landscape(track, "Spa")
    assert np.array_equal(first["trees"].mesh.vertices, second["trees"].mesh.vertices)
