"""Emblems, decals and garages of the teams. No team is named here: the names live in viewer/liveries.py only."""
import warnings

import numpy as np
import pytest
from PIL import Image, ImageDraw

from f1sim.car.params import CARS
from f1sim.track.road import load_road
from f1sim.viewer import decal_sheet, emblems
from f1sim.viewer.car_mesh import build_car_mesh, build_car_parts, panel
from f1sim.viewer.decals import car_decals
from f1sim.viewer.liveries import LIVERIES, SHAPES, TEAMS, badges
from f1sim.viewer.pit_area import pit_area
from f1sim.viewer.pit_teams import NEUTRAL, box_teams, garage_signs, team_colours

BOXES = 11
RED = (200, 10, 20)


def logo(folder, name, colour=(255, 255, 255)):
    """A test picture: a ring on a transparent ground."""
    picture = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    ImageDraw.Draw(picture).ellipse((8, 8, 88, 88), outline=(*colour, 255), width=14)
    picture.save(folder / name, lossless=True)


# ---------------------------------------------------------------- garages

def test_box_k_belongs_to_team_k_of_the_field():
    assert box_teams(16, BOXES)[:8] == TEAMS and box_teams(22, BOXES) == LIVERIES
    assert box_teams(16, BOXES)[8:] == (None,) * 3  # nobody stops there


def test_boxes_wear_the_colours_of_their_team_and_empty_ones_are_grey():
    body, accent = team_colours(box_teams(16, BOXES), BOXES)
    assert np.allclose(body[:8] * 255, [t.body for t in TEAMS]) and np.allclose(accent[:8] * 255, [t.accent for t in TEAMS])
    assert np.allclose(body[8:] * 255, NEUTRAL[0]) and np.allclose(accent[8:] * 255, NEUTRAL[1])


def test_without_a_field_the_garages_keep_the_invented_teams():
    body, _ = team_colours(None, BOXES)
    assert np.allclose(body * 255, [t.body for t in LIVERIES])


def test_the_pits_are_painted_for_the_teams_they_are_given():
    road = load_road("Spielberg", CARS["f1-2025"])
    area = pit_area(road.track)
    ours, others = area.paint(road, box_teams(16, BOXES)), area.paint(road, box_teams(22, BOXES))
    assert np.array_equal(ours.vertices, others.vertices) and not np.array_equal(ours.colors, others.colors)
    assert not np.array_equal(area.solids(box_teams(16, BOXES))[0].colors, area.solids()[0].colors)


def test_every_used_garage_has_a_sign_in_front_of_its_wall_that_reads_from_the_lane():
    road = load_road("Spielberg", CARS["f1-2025"])
    area = pit_area(road.track)
    mesh, uvs, foot = garage_signs(area, box_teams(16, BOXES))
    assert len(mesh.vertices) == len(uvs) == len(foot) == 4 * 8
    corners = mesh.vertices.reshape(-1, 4, 3)
    middle = corners.mean(axis=1)[:, [0, 2]]
    assert (((middle - area.garage[:8]) * area.box_out[:8]).sum(axis=1) < -0.25).all()
    # from the lane, looking at the garages, text runs to the right: up x ahead in this left-handed world
    right = np.column_stack([area.box_out[:, 1], -area.box_out[:, 0]])[:8]
    assert (((corners[:, 1] - corners[:, 0])[:, [0, 2]] * right).sum(axis=1) > 0).all()
    assert (uvs.reshape(-1, 4, 2)[:, 1, 0] > uvs.reshape(-1, 4, 2)[:, 0, 0]).all()


# ---------------------------------------------------------------- emblems

def test_a_white_logo_is_tinted(tmp_path):
    logo(tmp_path, "ABC.webp")
    made = np.asarray(emblems.emblem("ABC", "disc", RED, 128, tmp_path))
    seen = made[..., 3] > 200
    assert made.shape == (128, 128, 4) and 0.1 < seen.mean() < 0.6
    assert np.abs(made[seen][:, :3].astype(int) - RED).max() <= 2


def test_a_coloured_logo_keeps_its_colours(tmp_path):
    logo(tmp_path, "ABC.png", (0, 200, 0))
    made = np.asarray(emblems.emblem("ABC", "disc", RED, 128, tmp_path))
    assert np.median(made[made[..., 3] > 200][:, 1]) > 180


@pytest.mark.parametrize("shape", SHAPES)
def test_without_a_file_an_own_emblem_is_drawn(tmp_path, shape):
    made = np.asarray(emblems.emblem("ABC", shape, RED, 128, tmp_path))
    assert 0.25 < (made[..., 3] > 200).mean() < 0.85
    assert (made[0, 0, 3], made[-1, -1, 3]) == (0, 0)


def test_a_broken_file_is_reported_and_the_own_emblem_takes_its_place(tmp_path):
    (tmp_path / "ABC.png").write_bytes(b"not a picture")
    with pytest.warns(UserWarning, match="ABC.png"):
        made = emblems.emblem("ABC", "disc", RED, 128, tmp_path)
    assert np.array_equal(np.asarray(made), np.asarray(emblems.emblem("ABC", "disc", RED, 128, tmp_path / "none")))


# ---------------------------------------------------------------- the sheet with all decals

@pytest.mark.parametrize("cars", [16, 22])
def test_the_sheet_holds_every_decal_of_every_team(tmp_path, cars):
    teams = badges(cars)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sheet = decal_sheet.draw(teams, tmp_path)
    assert all(side & (side - 1) == 0 for side in sheet.size)  # the graphics card halves it again and again
    alpha = np.asarray(sheet)[..., 3]
    for row in range(len(teams)):
        for name in decal_sheet.CELLS:
            u0, v0, u1, v1 = decal_sheet.place(name, row, len(teams))
            inside = alpha[round((1 - v1) * sheet.height):round((1 - v0) * sheet.height), round(u0 * sheet.width):round(u1 * sheet.width)]
            assert (inside > 200).mean() > 0.04, name
            edge = np.concatenate([inside[0], inside[-1], inside[:, 0], inside[:, -1]])
            assert name == "sign" or not edge.any(), name  # else it would show on its neighbour from far away


# ---------------------------------------------------------------- decals on a car

def test_decals_lie_just_outside_the_body_and_mirror_on_both_sides():
    length, width = 5.6, 2.0
    mesh, uvs = car_decals(0, 8, False, length, width)
    assert len(mesh.vertices) == len(uvs) == 4 * 8 and len(mesh.triangles) == 16
    quads = mesh.vertices.reshape(-1, 4, 3)
    sides = quads[:6]
    assert (np.sign(sides[:, :, 0]) == np.sign(sides[:, :1, 0])).all()
    for quad in sides:  # seen from the right (x > 0) text runs forward, from the left backward
        assert (quad[1, 2] - quad[0, 2]) * np.sign(quad[0, 0]) > 0
    body = build_car_parts((1, 1, 1), length, width).body.vertices
    assert (np.abs(mesh.vertices).max(axis=0) <= np.abs(body).max(axis=0) + 0.02).all()


def test_the_second_car_has_another_number_and_the_rest_in_common():
    first, second = (car_decals(3, 8, second, 5.6, 2.0)[1].reshape(-1, 4, 2) for second in (False, True))
    differ = (first != second).any(axis=(1, 2))
    assert differ.sum() == 3  # nose and both sides of the fin


def test_panels_are_the_blocks_that_the_car_is_made_of():
    centre, rear, front, depth = panel("sidepod", 5.6, 2.0)
    car = build_car_mesh((1, 1, 1), 5.6, 2.0).vertices
    corner = np.array(centre) + (rear[0] / 2, rear[1] / 2, -depth / 2)
    assert np.abs(car - corner).sum(axis=1).min() < 1e-9
