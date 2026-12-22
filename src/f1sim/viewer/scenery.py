"""Window set-up and drawing of a circuit with its surroundings, shared by every viewer."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from panda3d.core import AntialiasAttrib, Filename, SamplerState, TransparencyAttrib, loadPrcFileData
from ursina import Entity, Mesh, Texture, Ursina, camera, color, scene, window
from ursina.shaders import unlit_shader

from f1sim.track.mesh import (MeshData, build_brake_boards, build_drs_lines, build_grid_boxes, build_roadside,
                              build_rubber_groove, build_track_meshes, edge_heights)

from . import textures, trackside
from .decals import sheet_texture
from .landscape import GROUND_TILE_M, Part, build_landscape
from .pit_area import clear_kerbs, clear_posts, graded, pit_area
from .pit_teams import box_teams, garage_signs
from .runoff_ground import settled
from .terrain import Terrain, drawn_height
from .themes import PAVEMENT, THEMES
from .world_shader import world_shader

FOG_END_M, SKY_RADIUS_M, CLIP_FAR_M = 9000.0, 15000.0, 40000
ASPHALT_TILE_M = 14.0
WINDOW_SIZE = (1600, 900)
SHADOW_OFFSET = 4   # shadows lie on the ground, whose triangles they do not match exactly
TREE_SHADOWS = "tree shadows"  # by this name rain.py finds them: there are none under a grey sky
RUNOFF_OFFSET = 1
GROOVE_ALPHA = 0.55
PAINT_OFFSETS = {"groove": 1, "lines": 2, "kerbs": 2, "drs": 2, "start": 3, "grid": 3}


def open_window(title: str, offscreen: bool = False) -> Ursina:
    loadPrcFileData("", "framebuffer-multisample 1\nmultisamples 4")
    app = Ursina(title=title, borderless=False, development_mode=False, size=WINDOW_SIZE,
                 window_type="offscreen" if offscreen else "onscreen")
    camera.clip_plane_near, camera.clip_plane_far = 0.5, CLIP_FAR_M
    scene.setAntialias(AntialiasAttrib.MMultisample)
    Entity.default_shader = world_shader
    if offscreen:  # off-screen buffers never fire the resize event that sizes the text layer
        window.update_aspect_ratio()
    return app


def to_entity(data: MeshData, depth_offset: int = 0, uvs=None, **options) -> Entity:
    mesh = Mesh(vertices=data.vertices.tolist(), triangles=data.triangles.ravel().tolist(),
                colors=data.colors.tolist(), uvs=None if uvs is None else uvs.tolist())
    entity = Entity(model=mesh, double_sided=True, **options)
    entity.setDepthOffset(depth_offset)  # keeps paint above asphalt at long range
    return entity


@lru_cache(maxsize=None)
def _texture(kind: str) -> Texture:
    """Tiling texture with mipmaps, so it does not shimmer at speed."""
    made = Texture(getattr(textures if hasattr(textures, kind) else trackside, kind)(), filtering="mipmap")
    panda = made._texture
    panda.setWrapU(SamplerState.WM_repeat)
    panda.setWrapV(SamplerState.WM_repeat)
    panda.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    panda.setAnisotropicDegree(8)
    return made


def draw_track(road, n_cars: int | None = None) -> list[Entity]:
    """Everything outside the cars. Returns the entities so the caller can remove them. `n_cars`: size of a field of teams,
    whose garages these are."""
    track = road.track
    area = pit_area(track)
    teams = box_teams(n_cars, len(area.box)) if area and n_cars else None
    theme, parts = THEMES[track.name], build_landscape(track, track.name, teams)
    terrain = graded(Terrain(road, theme.grass, PAVEMENT if theme.street else None), area, road)
    height, _ = drawn_height(road)
    middle = (track.centre.min(axis=0) + track.centre.max(axis=0)) / 2
    window.color = color.rgb(*theme.horizon)

    # The far backdrop is painted first, without depth.
    backdrop = [_sky(theme, middle, terrain.mean),
                to_entity(parts["hills"].mesh, shader=unlit_shader, y=terrain.mean)]
    for order, entity in enumerate(backdrop):
        entity.setBin("background", order)
        entity.setDepthTest(False)
        entity.setDepthWrite(False)

    ground = to_entity(terrain.mesh, uvs=terrain.mesh.vertices[:, [0, 2]] / GROUND_TILE_M, texture=_texture("ground"))
    shade = to_entity(terrain.raised(parts["shadows"].mesh), SHADOW_OFFSET, name=TREE_SHADOWS)
    shade.setTransparency(TransparencyAttrib.MAlpha)
    shade.setDepthWrite(False)
    solid = [ground, shade, *_runoff(terrain, parts["runoff"].mesh), _road(track, *edge_heights(track, height, road.bank)),
             to_entity(clear_posts(build_roadside(track, height)["posts"], area)),
             *_track_paint(road, height, area)]
    solid += [to_entity(terrain.raised(parts[name].mesh, parts[name].foot)) for name in ("stands", "barriers", "trees", "roofs", "bridge", "landmarks")
              if len(parts[name].mesh.vertices)]
    solid.append(to_entity(area.raised(road, parts["gantry"]) if area else terrain.raised(parts["gantry"].mesh)))
    if area:
        solid += _pits(road, area, parts["pits"], teams)
        solid += _signs(road, area, teams, n_cars) if teams else []
    solid += _trackside(terrain, parts)
    if len(parts["walls"].mesh.vertices):
        solid.append(to_entity(terrain.raised(parts["walls"].mesh, parts["walls"].foot), uvs=parts["walls"].uvs, texture=_texture("facade")))
    scene.fog_color = color.rgb(*theme.horizon)
    set_haze(True)
    return backdrop + solid


def _track_paint(road, height, area) -> list[Entity]:
    """Road markings, rubber groove, DRS lines, starting grid boxes, and braking boards."""
    track = road.track
    paint = build_track_meshes(track, height, road.bank)
    paint["kerbs"] = clear_kerbs(paint["kerbs"], area)
    paint["groove"] = build_rubber_groove(track, height, road.bank)
    paint["drs"] = build_drs_lines(track, _drs_zones(road), height, road.bank)
    paint["grid"] = build_grid_boxes(track, height, road.bank)
    made = []
    for key, offset in PAINT_OFFSETS.items():
        if not len(paint[key].vertices):
            continue
        entity = to_entity(paint[key], offset)
        if key == "groove":
            entity.setTransparency(TransparencyAttrib.MAlpha)
            entity.setColorScale(1, 1, 1, GROOVE_ALPHA)
            entity.setDepthWrite(False)
        made.append(entity)
    brake_boards = build_brake_boards(track, height)
    if len(brake_boards.vertices):
        made.append(to_entity(brake_boards))
    return made


def _drs_zones(road) -> tuple[tuple[float, float], ...]:
    """(start_s, end_s) tuples extracted from road.drs boolean mask, preserving wrap-around."""
    drs = np.asarray(road.drs, dtype=bool)
    if not drs.any() or drs.all():
        return ()
    s = road.track.s
    starts = np.flatnonzero(drs & ~np.roll(drs, 1))
    ends = np.flatnonzero(~drs & np.roll(drs, 1))
    return tuple((float(s[i]), float(s[ends[np.searchsorted(ends, i) % len(ends)]])) for i in starts)


def _runoff(terrain, mesh) -> list[Entity]:
    """Gravel and asphalt on the ground, below the kerbs and lines."""
    if not len(mesh.vertices):
        return []
    return [to_entity(settled(terrain.raised(mesh), terrain.at), RUNOFF_OFFSET, uvs=mesh.vertices[:, [0, 2]] / GROUND_TILE_M, texture=_texture("ground"))]


def _trackside(terrain, parts) -> list[Entity]:
    """Advertising boards, and the wire of the catch fences, which one sees through."""
    made = []
    if len(parts["boards"].mesh.vertices):
        made.append(to_entity(terrain.raised(parts["boards"].mesh), uvs=parts["boards"].uvs, texture=_texture("board_texture")))
    if len(parts["fences"].mesh.vertices):
        wire = to_entity(terrain.raised(parts["fences"].mesh), uvs=parts["fences"].uvs, texture=_texture("fence_texture"))
        wire.setTransparency(TransparencyAttrib.MAlpha)
        wire.setDepthWrite(False)
        made.append(wire)
    return made


def _pits(road, area, solids, teams) -> list[Entity]:
    asphalt = area.surface(road)
    return [to_entity(asphalt.mesh, uvs=asphalt.uvs, texture=_texture("paving")),
            to_entity(area.paint(road, teams), PAINT_OFFSETS["lines"]), to_entity(area.raised(road, solids))]


def _signs(road, area, teams, n_cars: int) -> list[Entity]:
    mesh, uvs, foot = garage_signs(area, teams)
    return [to_entity(area.raised(road, Part(mesh, foot=foot)), uvs=uvs, texture=sheet_texture(n_cars))]


def set_haze(on: bool) -> None:
    """Haze gives depth at eye level but would hide the circuit from an overview far above it."""
    scene.fog_density = (0, FOG_END_M if on else FOG_END_M * 1000)


def _road(track, h_left, h_right) -> Entity:
    """The asphalt, with its first station repeated at the end so the texture closes cleanly."""
    closed = lambda a: np.concatenate([a, a[:1]])
    left, right = closed(track.left), closed(track.right)
    n = len(left)
    along = np.append(track.s, track.length) * round(track.length / ASPHALT_TILE_M) / track.length
    vertices = np.vstack([np.column_stack([e[:, 0], closed(h), e[:, 1]]) for e, h in ((left, h_left), (right, h_right))])
    uvs = np.vstack([np.column_stack([np.full(n, side), along]) for side in (0.0, 1.0)])
    i = np.arange(n - 1)
    triangles = np.vstack([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + 1 + n, i + n])])
    return to_entity(MeshData(vertices, triangles, np.ones((2 * n, 4))), uvs=uvs, texture=_texture("asphalt"))


def _grid(rows: int, columns: int) -> np.ndarray:
    k = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)[None]).ravel()
    up = k + columns + 1
    return np.vstack([np.column_stack([k, k + 1, up]), np.column_stack([k + 1, up + 1, up])])


def _sky(theme, middle, level) -> Entity:
    """Dome whose lower rim sits just under the horizon."""
    rows, columns = 16, 64
    around, up = np.meshgrid(np.linspace(0, 1, columns + 1), np.linspace(0, 1, rows + 1))
    a, e = around.ravel() * 2 * np.pi, up.ravel() * np.pi / 2
    vertices = SKY_RADIUS_M * np.column_stack([np.cos(e) * np.cos(a), np.sin(e) - 0.008, np.cos(e) * np.sin(a)])
    vertices += [middle[0], level, middle[1]]
    picture = Texture(textures.sky(theme.zenith, theme.horizon, theme.clouds), filtering="bilinear")
    picture._texture.setWrapV(SamplerState.WM_clamp)
    uvs = np.column_stack([around.ravel(), up.ravel()])
    return to_entity(MeshData(vertices, _grid(rows, columns), np.ones((len(vertices), 4))), uvs=uvs,
                     texture=picture, shader=unlit_shader)


def save_png(app: Ursina, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not app.win.saveScreenshot(Filename.fromOsSpecific(str(path.resolve()))):
        raise RuntimeError(f"could not write {path}")
