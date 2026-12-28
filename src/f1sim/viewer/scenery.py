"""Window set-up and drawing of a circuit with its surroundings, shared by every viewer."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from panda3d.core import AntialiasAttrib, Filename, SamplerState, TransparencyAttrib, loadPrcFileData
from ursina import Entity, Mesh, Texture, Ursina, camera, color, scene, window
from ursina.shaders import unlit_shader

from f1sim.track.mesh import (MeshData, build_brake_boards, build_drs_lines, build_grid_boxes,
                              build_rubber_groove, build_track_meshes, edge_heights)

from . import foliage, quality, scene_light, textures, trackside
from . import world_shader as made_of
from .decals import sheet_texture
from .landscape import Part, build_landscape
from .pit_area import clear_kerbs, graded, pit_area
from .pit_teams import box_teams, garage_signs
from .runoff_ground import settled, skirted
from .start_lights import COLUMNS
from .terrain import Terrain, drawn_height
from .themes import PAVEMENT, THEMES
from .world_shader import sky_shader, world_shader

FOG_END_M, SKY_RADIUS_M, CLIP_FAR_M = scene_light.SIGHT_M, 15000.0, 40000
ASPHALT_TILE_M = 14.0
WINDOW_SIZE = (1600, 900)
SHADOW_OFFSET = 4   # shadows lie on the ground, whose triangles they do not match exactly
TREE_SHADOWS = "tree shadows"  # by this name rain.py finds them: there are none under a grey sky
RUNOFF_OFFSET = 1
GROOVE_ALPHA = 0.62
START_LIGHT = 5.0       # how bright the red lamps of a start are [E]
WORN = {"kerbs": 0.75, "lines": 0.35, "start": 0.5, "grid": 0.4, "drs": 0.4}   # how black tyres have made the paint, 0..1 [E]
CASTERS = ("stands", "barriers", "trees", "roofs", "walls", "landmarks", "gantry", "pits", "masts", "boards")
RUBBER_WIDE_M, RUBBER_LIFT_M = 5.2, 0.004   # [E]
PAINT_OFFSETS = {"groove": 1, "lines": 2, "kerbs": 2, "drs": 2, "start": 3, "grid": 3}


def open_window(title: str, offscreen: bool = False) -> Ursina:
    loadPrcFileData("", f"framebuffer-multisample 1\nmultisamples {quality.current().samples}")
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
    entity.drawn = data
    return entity


@lru_cache(maxsize=None)
def _texture(kind: str) -> Texture:
    """Tiling texture with mipmaps, so it does not shimmer at speed."""
    makers = {**vars(textures), **vars(trackside), **vars(foliage)}
    made = Texture(foliage.tree_picture(kind) if kind in foliage.CARD_WIDE else makers[kind](), filtering="mipmap")
    panda = made._texture
    panda.setWrapU(SamplerState.WM_repeat)
    panda.setWrapV(SamplerState.WM_repeat)
    panda.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    panda.setAnisotropicDegree(8)
    return made


def draw_track(road, n_cars: int | None = None, line=None) -> list[Entity]:
    """Everything outside the cars. Returns the entities so the caller can remove them. `n_cars`: size of a field of teams,
    whose garages these are. `line`: the racing line, where rubber lies on the road."""
    track = road.track
    area = pit_area(track)
    teams = box_teams(n_cars, len(area.box)) if area and n_cars else None
    theme, parts = THEMES[track.name], build_landscape(track, track.name, teams)
    look = scene_light.shine(track, track.name, parts["lamps"].mesh.vertices[::16, [0, 2]])
    terrain = graded(Terrain(road, theme.grass, PAVEMENT if theme.street else None), area, road)
    height, _ = drawn_height(road)
    window.color = color.rgb(*look.horizon)
    backdrop = _backdrop(track, theme, look, parts["hills"].mesh, terrain.mean)
    ground = of(to_entity(terrain.mesh, name="ground"), made_of.GROUND)
    ground.height_at = terrain.at
    solid = [ground, *_ovals(terrain, parts["shadows"].mesh, look), *_runoff(terrain, parts["runoff"].mesh), _road(track, *edge_heights(track, height, road.bank)),
             *_track_paint(road, height, area, line)]
    for name in ("stands", "barriers", "roofs", "bridge", "landmarks", "masts"):
        if len(parts[name].mesh.vertices):
            solid.append(to_entity(terrain.raised(parts[name].mesh, parts[name].foot), name=name))
    solid += _start_lights(lambda part: area.raised(road, part) if area else terrain.raised(part.mesh), parts)
    if area:
        solid += _pits(road, area, parts["pits"], teams)
        solid += _signs(road, area, teams, n_cars) if teams else []
    solid += _trackside(terrain, parts) + _on_cards(terrain, parts, theme)
    if len(parts["lamps"].mesh.vertices):
        solid.append(of(to_entity(terrain.raised(parts["lamps"].mesh, parts["lamps"].foot)), made_of.LAMP, 4.0))
    if len(parts["walls"].mesh.vertices):
        solid.append(of(to_entity(terrain.raised(parts["walls"].mesh, parts["walls"].foot), uvs=parts["walls"].uvs, texture=_texture("facade"), name="walls"),
                        made_of.HOUSE))
    return backdrop + solid


def _start_lights(raised, parts) -> list[Entity]:
    """The gantry, and the red lamps of each column over their dark glass, hidden until they are on."""
    made = [to_entity(raised(parts["gantry"]), name="gantry")]
    for k in range(1, COLUMNS + 1):
        lamp = of(to_entity(raised(parts[f"start light {k}"]), name=f"start light {k}"), made_of.LAMP, START_LIGHT)
        lamp.visible = False
        made.append(lamp)
    return made


def _ovals(terrain, mesh: MeshData, look) -> list[Entity]:
    """Soft shadows under the trees, where sun_map.py draws no better ones."""
    if look.night or quality.current().sun_shadows:
        return []
    shade = to_entity(terrain.raised(mesh), SHADOW_OFFSET, name=TREE_SHADOWS)
    shade.setTransparency(TransparencyAttrib.MAlpha)
    shade.setDepthWrite(False)
    return [shade]


def of(entity: Entity, kind: float, *numbers: float) -> Entity:
    """Tell the shader what a thing is made of, see world_shader.py."""
    entity.set_shader_input("matter", tuple([kind, *numbers, 0.0, 0.0, 0.0][:4]))
    if not entity.model.hasTexture():
        entity.texture = _texture("grain")
    return entity


def casters(entities: list[Entity]) -> list[tuple[Entity, bool]]:
    """What throws a shadow, and whether it is a card with a picture that is clear in places."""
    return [(e, e.name == "trees") for e in entities if e.name in CASTERS]


def _backdrop(track, theme, look, hills: MeshData, level: float) -> list[Entity]:
    """Sky and hills, painted first and without depth."""
    middle = (track.centre.min(axis=0) + track.centre.max(axis=0)) / 2
    share = np.append(np.array(look.horizon) / np.array(theme.horizon) * (0.55 if look.night else 1.0), 1.0)
    made = [_sky(look, middle, level), to_entity(MeshData(hills.vertices, hills.triangles, np.clip(hills.colors * share, 0, 1)), shader=unlit_shader, y=level)]
    for order, entity in enumerate(made):
        entity.setBin("background", order)
        entity.setDepthTest(False)
        entity.setDepthWrite(False)
    return made


def _on_cards(terrain, parts, theme) -> list[Entity]:
    """Trees and people."""
    made = []
    for name, kind, texture in (("trees", made_of.LEAVES, theme.tree_kind), ("crowd", made_of.CROWD, "crowd_picture")):
        part = parts[name]
        if name == "trees" and quality.current().trees < 1:
            keep = max(1, round(len(part.mesh.triangles) / 6 * quality.current().trees)) * 6
            part = Part(MeshData(part.mesh.vertices, part.mesh.triangles[_fewer(len(part.mesh.triangles), keep)], part.mesh.colors), part.uvs, part.foot)
        if len(part.mesh.vertices):
            made.append(of(to_entity(terrain.raised(part.mesh, part.foot), uvs=part.uvs, texture=_texture(texture), name=name), kind))
    return made


def _fewer(count: int, keep: int) -> np.ndarray:
    """The cards of the first trees: triangles come as all first halves of the cards, then all second ones."""
    half = np.arange(keep // 2)
    return np.concatenate([half, half + count // 2])


def _track_paint(road, height, area, line) -> list[Entity]:
    """Road markings, rubber groove, DRS lines, starting grid boxes, and braking boards."""
    track = road.track
    paint = build_track_meshes(track, height, road.bank)
    paint["kerbs"] = clear_kerbs(paint["kerbs"], area)
    paint["drs"] = build_drs_lines(track, _drs_zones(road), height, road.bank)
    paint["grid"] = build_grid_boxes(track, height, road.bank)
    made = [_rubber(road, height, line)]
    for key, offset in PAINT_OFFSETS.items():
        if key != "groove" and len(paint[key].vertices):
            made.append(of(to_entity(paint[key], offset), made_of.PAINTED, WORN[key]))
    brake_boards = build_brake_boards(track, height)
    if len(brake_boards.vertices):
        made.append(to_entity(brake_boards))
    return made


def rubber_mesh(road, height, line=None) -> tuple[MeshData, np.ndarray]:
    """The dark band where most cars drive: round the racing line where there is one, else where bends suggest it. Its uvs run
    across it and, in metres, along it."""
    track = road.track
    if line is None:
        mesh = build_rubber_groove(track, height, road.bank)
    else:
        offset = np.interp(track.s, line.station_s, line.offset, period=track.length)
        edges = [np.clip(offset + side * RUBBER_WIDE_M / 2, 0.1 - track.w_right, track.w_left - 0.1) for side in (1, -1)]
        points = [np.column_stack([*(track.centre + track.normal * e[:, None]).T, height + e * np.tan(road.bank) + RUBBER_LIFT_M])[:, [0, 2, 1]] for e in edges]
        n = np.arange(len(track.s))
        after = (n + 1) % len(n)
        mesh = MeshData(np.vstack(points), np.vstack([np.column_stack([n, after, n + len(n)]), np.column_stack([after, after + len(n), n + len(n)])]),
                        np.ones((2 * len(n), 4)))
    half = len(mesh.vertices) // 2
    return mesh, np.column_stack([np.repeat([0.0, 1.0], half), np.tile(track.s, 2)])


def _rubber(road, height, line) -> Entity:
    mesh, uvs = rubber_mesh(road, height, line)
    entity = of(to_entity(mesh, PAINT_OFFSETS["groove"], uvs=uvs), made_of.RUBBER, GROOVE_ALPHA)
    entity.setTransparency(TransparencyAttrib.MAlpha)
    entity.setDepthWrite(False)
    return entity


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
    return [of(to_entity(skirted(settled(terrain.raised(mesh), terrain.at)), RUNOFF_OFFSET), made_of.GROUND)]


def _trackside(terrain, parts) -> list[Entity]:
    """Advertising boards, and the wire of the catch fences, which one sees through."""
    made = []
    if len(parts["boards"].mesh.vertices):
        made.append(to_entity(terrain.raised(parts["boards"].mesh), uvs=parts["boards"].uvs, texture=_texture("board_texture"), name="boards"))
    if len(parts["fences"].mesh.vertices):
        wire = to_entity(terrain.raised(parts["fences"].mesh), uvs=parts["fences"].uvs, texture=_texture("fence_texture"))
        wire.setTransparency(TransparencyAttrib.MAlpha)
        wire.setDepthWrite(False)
        made.append(wire)
    return made


def _pits(road, area, solids, teams) -> list[Entity]:
    asphalt = area.surface(road)
    return [of(to_entity(asphalt.mesh, uvs=asphalt.uvs), made_of.PAVED), of(to_entity(area.paint(road, teams), PAINT_OFFSETS["lines"]), made_of.PAINTED, 0.4),
            to_entity(area.raised(road, solids), name="pits")]


def _signs(road, area, teams, n_cars: int) -> list[Entity]:
    mesh, uvs, foot = garage_signs(area, teams)
    return [to_entity(area.raised(road, Part(mesh, foot=foot)), uvs=uvs, texture=sheet_texture(n_cars))]


def set_haze(on: bool) -> None:
    """Haze gives depth at eye level but would hide the circuit from an overview far above it."""
    scene.setShaderInput("fog_end", FOG_END_M if on else FOG_END_M * 1000)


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
    return of(to_entity(MeshData(vertices, triangles, np.ones((2 * n, 4))), uvs=uvs), made_of.ROAD)


def _grid(rows: int, columns: int) -> np.ndarray:
    k = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)[None]).ravel()
    up = k + columns + 1
    return np.vstack([np.column_stack([k, k + 1, up]), np.column_stack([k + 1, up + 1, up])])


def _sky(look, middle, level) -> Entity:
    """Dome whose lower rim sits just under the horizon."""
    rows, columns = 16, 64
    around, up = np.meshgrid(np.linspace(0, 1, columns + 1), np.linspace(0, 1, rows + 1))
    a, e = around.ravel() * 2 * np.pi, up.ravel() * np.pi / 2
    vertices = SKY_RADIUS_M * np.column_stack([np.cos(e) * np.cos(a), np.sin(e) - 0.008, np.cos(e) * np.sin(a)])
    vertices += [middle[0], level, middle[1]]
    picture = Texture(textures.sky(look.zenith, look.horizon, look.clouds), filtering="bilinear")
    picture._texture.setWrapV(SamplerState.WM_clamp)
    uvs = np.column_stack([around.ravel(), up.ravel()])
    dome = to_entity(MeshData(vertices, _grid(rows, columns), np.ones((len(vertices), 4))), uvs=uvs, texture=picture, shader=sky_shader)
    dome.set_shader_input("middle", (float(middle[0]), float(level), float(middle[1])))
    return dome


def save_png(app: Ursina, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not app.win.saveScreenshot(Filename.fromOsSpecific(str(path.resolve()))):
        raise RuntimeError(f"could not write {path}")
