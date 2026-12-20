"""Rain in the race window: falling drops, a grey sky, less light and shorter sight, the wet road and the cars' spray.

All of it follows the simulated weather (sim/weather.py). In a dry race nothing is made and nothing is changed.
How much of each a given rain brings, marked [E], is an estimate to look right; the drivers do not see worse for it.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from panda3d.core import (GeomNode, GeomTriangles, LVecBase3f, LVecBase4f, NodePath, OmniBoundingVolume, Shader, ShaderInput,
                          TransparencyAttrib)
from ursina import Entity, scene

from f1sim.sim.weather import Sky

from .cameras import CHASE_FOV, TRACKSIDE
from .scenery import FOG_END_M, TREE_SHADOWS
from .spray import Spray
from .themes import THEMES
from .wet_road import NOISE, WetRoad
from .widgets import make_geom

NAME = "rain"              # of the node that holds all of it
LOOK_S = 0.5               # between looks whether it rains, while it is dry
SETTLE_S = 3.0             # the sky follows the rain this slowly
STEP = 0.02                # a smaller change of the light is not passed on to the whole scene
DAMP_MM = 0.02             # less water than this on the wettest patch counts as dry
MOST_DROPS, FULL_MM_H = 10000, 40.0
BOX_M = (26.0, 16.0, 26.0)  # drops are drawn in a box this large round the camera
FALL_MPS = 8.5             # of large drops [P]
EXPOSURE_S = 0.020         # a drop is drawn as long as the way it moves in this time [E]
FASTEST_MPS = 130.0        # a camera that moves faster has jumped
GREY, DARK_GREY = np.array([0.69, 0.72, 0.75]), np.array([0.50, 0.53, 0.57])  # sky near the horizon in light and heavy rain
HILLS_M = 5000.0           # how far off the painted hills are

_DROPS_VERTEX = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec4 shift;   // where the drops are in their box, and the share of them that falls
uniform vec4 moving;  // of the drops past the camera in m/s, and how far the lens is zoomed in
uniform vec3 box;
in vec4 p3d_Vertex;
in vec4 p3d_Color;    // end of the streak, its side, a random number, another
out float strength;
out float across;
void main() {
    float zoom = moving.w;
    vec3 at = (mod(p3d_Vertex.xyz - shift.xyz, box) - 0.5 * box) * zoom;
    vec3 way = moving.xyz * """ + f"{EXPOSURE_S}" + """;
    float far = length(at);
    float wide = max(0.0022 * zoom, far * 0.00075 / zoom);
    vec3 side = normalize(cross(way, at) + vec3(1e-5, 0.0, 0.0));
    across = p3d_Color.g * 2.0 - 1.0;
    at += way * (p3d_Color.r - 0.5) + side * wide * across;
    strength = smoothstep(0.5, 1.6, far / zoom) * (1.0 - smoothstep(0.30, 0.5, far / zoom / box.x)) * (0.5 + 0.5 * p3d_Color.a);
    gl_Position = p3d_Color.b < shift.w ? p3d_ModelViewProjectionMatrix * vec4(at, 1.0) : vec4(0.0, 0.0, 2.0, 1.0);
}
"""
_DROPS_FRAGMENT = """#version 130
uniform vec4 light;
in float strength;
in float across;
out vec4 colour;
void main() { colour = vec4(light.rgb * 1.22, 0.48 * strength * (1.0 - across * across)); }
"""
_CLOUD_VERTEX = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
out vec3 way;
void main() { way = p3d_Vertex.xyz; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
_CLOUD_FRAGMENT = "#version 130\n" + NOISE + """
uniform vec4 light;
uniform vec4 cloud;  // how much of the sky is covered, how much of the hills is hidden, and the drift of the clouds
in vec3 way;
out vec4 colour;
void main() {
    vec3 to = normalize(way);
    float up = max(to.y, 0.0);
    vec2 place = to.xz / (up + 0.18) * 1.6 + cloud.zw;
    float lumps = 0.55 * noise(place) + 0.30 * noise(place * 2.3 + 7.0) + 0.15 * noise(place * 5.1);
    float shade = 1.0 - smoothstep(0.02, 0.5, up) * (0.10 + 0.42 * smoothstep(0.35, 0.75, lumps));
    float cover = mix(cloud.y, 1.0, smoothstep(0.06, 0.24, up));  // the hills end about there
    colour = vec4(light.rgb * shade, cloud.x * cover);
}
"""


def drops(rain: float) -> float:
    """Share of the drawn drops that fall at `rain` mm/h. Rain twice as heavy is not twice as many drops [E]."""
    return float(min(rain / FULL_MM_H, 1.0) ** 0.55)


def overcast(rain: float, water: float, cloud: float = 0.0) -> float:
    """0 the circuit's own sky, 1 all grey. `cloud`: the same of the weather. `water`: mm on the road; while it dries the clouds are still breaking up [E]."""
    return float(max(cloud, min(rain / 1.5, 1.0) ** 0.5, 0.5 * min(water / 0.2, 1.0)))


def sight_m(rain: float) -> float:
    """Distance at which haze hides everything [E]."""
    return FOG_END_M / (1 + 0.22 * rain)


def daylight(cover: float, rain: float) -> float:
    """Light on everything, as a share of a dry day's [E]."""
    return 1 - cover * (0.20 + 0.20 * min(rain / 25.0, 1.0))


def horizon(own, cover: float, rain: float) -> np.ndarray:
    grey = GREY + (DARK_GREY - GREY) * min(rain / 25.0, 1.0)
    return np.array(own) + (grey - np.array(own)) * cover


class RainView:
    """Made with every circuit; draws nothing until the simulation has clouds, rain or water."""

    def __init__(self, view):
        self.view, self.parts = view, None
        self.sky = next((e for e in getattr(view.sim, "effects", ()) if isinstance(e, Sky)), None)
        self._wait, self._rain, self._water, self._cover, self._told = 0.0, 0.0, 0.0, 0.0, None
        self._last, self._moving, self._shift, self._drift = None, np.zeros(3), np.zeros(3), 0.0
        self._opening = True
        for left in scene.findAllMatches(NAME):  # of the circuit before this one
            left.removeNode()
        _forget_light()

    def draw(self, pose: np.ndarray, dt: float) -> None:
        """After the camera has been placed."""
        if self.sky is None:
            return
        self._wait -= dt
        if self._wait <= 0:
            self._wait, self._water = LOOK_S, float(self.sky.water[0].max())
        w = self.sky.weather
        wet, opening = w.rain > 0 or w.cloud > 0 or self._water > DAMP_MM, self._opening
        self._opening = False
        if not wet and self._told is None:
            return
        if self.parts is None:
            self.parts = self._make()
        self._settle(wet, 1.0 if opening else 1 - np.exp(-dt / SETTLE_S))
        if self._told is not None:
            self._draw(pose, dt)

    def _make(self) -> SimpleNamespace:
        root = scene.attachNewNode(NAME)
        return SimpleNamespace(root=root, road=WetRoad(root, self.view.sim.roads[0], self.sky.water[0]),
                               spray=Spray(root, len(self.view.cars)), drops=_falling(root), cloud=_clouds(root),
                               lit=_lit(self.view))

    def _settle(self, wet: bool, share: float) -> None:
        """Light and sky go this share of the way to what the rain asks for."""
        rain = self.sky.weather.rain
        self._cover += share * ((overcast(rain, self._water, self.sky.weather.cloud) if wet else 0.0) - self._cover)
        self._rain += share * (rain - self._rain)
        if not wet and self._cover < STEP:
            self._clear_up()
            return
        told = np.array([self._cover, min(self._rain / 25.0, 2.0)])
        if self._told is None or np.abs(told - self._told).max() > STEP:
            self._told = told
            self._light(self._cover, self._rain)
            self.parts.root.show()

    def _light(self, cover: float, rain: float) -> None:
        share = daylight(cover, rain)
        tint = np.array([0.98 * share, share, 1.02 * share, 1.0])
        scene.setColorScale(*tint)
        for entity, own in self._still_lit():  # the library cuts its models off from the scene's colour
            entity.model.setColorScale(*(own * tint * [1, 1, 1, 1 - 0.75 * cover if entity.name == TREE_SHADOWS else 1]))
        rgb = horizon(THEMES[self.view.track.name].horizon, cover, rain)
        self._colour = tuple(map(float, rgb))
        _override(fog_color=(*self._colour, 1.0), fog_start=0.0, fog_end=sight_m(rain))

    def _still_lit(self) -> list[tuple]:
        return [(e, own) for e, own in self.parts.lit if not e.isEmpty() and e.model]

    def _clear_up(self) -> None:
        for entity, own in self._still_lit():
            entity.model.setColorScale(*own)
        _forget_light()
        self._told, self._cover, self._rain = None, 0.0, 0.0
        self.parts.root.hide()

    def _draw(self, pose, dt: float) -> None:
        view, sim, shot, rain = self.view, self.view.sim, self.view.shot, self._rain
        _override(camera_world_position=shot.position)  # the library leaves it at the origin for the cars
        eye, light = (*shot.position, sight_m(rain)), (*self._colour, drops(rain))
        self.parts.road.show(self.sky.water[0], eye, light, dt)
        away = np.hypot(pose[:, 0] - shot.position[0], pose[:, 1] - shot.position[2])
        self.parts.spray.show(pose, sim.v, self.sky.depth, self._bends(), away, eye, light,
                              None if view.view == TRACKSIDE else view.followed, dt)
        self._drift = (self._drift + 0.004 * dt) % 100.0
        self.parts.cloud.setPos(*shot.position)
        self.parts.cloud.setShaderInputs(light=light, cloud=(self._cover, self._cover * min(HILLS_M / sight_m(rain), 1.0),
                                                             self._drift, self._drift))
        self._fall(shot, light, dt)

    def _bends(self) -> np.ndarray:
        """1/m, how sharply each car turns, + to the left."""
        before, now = self.view.before, self.view.now
        turned = (now[:, 3] - before[:, 3] + np.pi) % (2 * np.pi) - np.pi
        return turned / np.maximum(np.hypot(*(now[:, :2] - before[:, :2]).T), 0.5)

    def _fall(self, shot, light: tuple, dt: float) -> None:
        path, place = self.parts.drops, np.array(shot.position)
        if light[3] < 0.005:
            path.hide()
            return
        path.show()
        zoom = float(np.tan(np.radians(CHASE_FOV / 2)) / np.tan(np.radians(shot.fov / 2)))
        zoom = max(zoom, 1.0)
        w = self.sky.weather
        fall = np.array([w.wind * np.cos(w.wind_towards), -FALL_MPS, w.wind * np.sin(w.wind_towards)])
        if dt > 0:
            speed = np.zeros(3) if self._last is None else (place - self._last) / dt
            self._moving = speed if np.linalg.norm(speed) < FASTEST_MPS else np.zeros(3)
        self._last = place
        self._shift = (self._shift + (self._moving - fall) * dt / zoom) % BOX_M
        past = fall - self._moving
        path.setPos(*shot.position)
        path.setShaderInputs(shift=(*map(float, self._shift), light[3]), moving=(*map(float, past), zoom), light=light)


def _override(**values) -> None:
    """Gives these to the shader of everything in the scene, whatever each thing was given itself."""
    for name, value in values.items():
        scene.setShaderInput(ShaderInput(name, LVecBase4f(*value) if np.size(value) == 4 else LVecBase3f(*value)
                                         if np.size(value) == 3 else LVecBase4f(value, 0, 0, 0), 1))


def _forget_light() -> None:
    scene.clearColorScale()
    for name in ("fog_color", "fog_start", "fog_end", "camera_world_position"):
        scene.clearShaderInput(name)


def _lit(view) -> list[tuple]:
    """(entity, its own colour) of all that daylight falls on, but for the cars' bodies, which follow the scene.
    The library's list may still hold things that are gone."""
    return [(e, np.array(tuple(e.color))) for e in scene.entities
            if not e.isEmpty() and e.model and e.shader is Entity.default_shader and not e.has_ancestor(view.guides)]


def _drawn(parent: NodePath, name: str, geom, vertex: str, fragment: str) -> NodePath:
    node = GeomNode(name)
    node.addGeom(geom)
    node.setBounds(OmniBoundingVolume())  # it is wherever the camera looks
    node.setFinal(True)
    path = parent.attachNewNode(node)
    path.setShader(Shader.make(Shader.SL_GLSL, vertex=vertex, fragment=fragment), 10)
    path.setTransparency(TransparencyAttrib.MAlpha)
    path.setDepthWrite(False)
    path.setTwoSided(True)
    return path


def _falling(parent: NodePath) -> NodePath:
    """One thin strip per drop, at a random place in the box; the shader moves and stretches them."""
    rng = np.random.default_rng(8)
    ends = np.tile([(0, 0), (1, 0), (1, 1), (0, 1)], (MOST_DROPS, 1))
    random = np.repeat(np.column_stack([rng.permutation(MOST_DROPS) / MOST_DROPS, rng.random(MOST_DROPS)]), 4, axis=0)
    base = np.arange(MOST_DROPS)[:, None] * 4
    geom = make_geom(np.repeat(rng.random((MOST_DROPS, 3)) * BOX_M, 4, axis=0), np.column_stack([ends, random]),
                     np.vstack([base + [0, 1, 2], base + [0, 2, 3]]), GeomTriangles)
    path = _drawn(parent, "drops", geom, _DROPS_VERTEX, _DROPS_FRAGMENT)
    path.setShaderInput("box", BOX_M)
    path.setBin("fixed", 0)  # after the spray, which is -1
    return path


def _clouds(parent: NodePath) -> NodePath:
    """A grey dome before the sky and the hills, and behind all else."""
    rows, columns = 12, 32
    around, up = np.meshgrid(np.linspace(0, 2 * np.pi, columns + 1), np.radians(np.linspace(-4, 90, rows + 1)))
    points = 100 * np.column_stack([(np.cos(up) * np.cos(around)).ravel(), np.sin(up).ravel(), (np.cos(up) * np.sin(around)).ravel()])
    k = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)).ravel()
    faces = np.vstack([np.column_stack([k, k + 1, k + columns + 1]), np.column_stack([k + 1, k + columns + 2, k + columns + 1])])
    path = _drawn(parent, "clouds", make_geom(points, np.ones((len(points), 4)), faces, GeomTriangles), _CLOUD_VERTEX, _CLOUD_FRAGMENT)
    path.setBin("background", 2)  # the sky is 0 and the hills are 1
    path.setDepthTest(False)
    return path
