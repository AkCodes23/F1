"""The water on the road as the simulation has it (sim/weather.py): a skin over the asphalt that darkens and shines.

The asphalt itself is never touched. Where the water lies and how deep it is comes from the simulation, in its patches of
10 m by half a metre. How dark and shiny a depth looks, and the puddles and rings inside a patch, are decoration.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (ColorBlendAttrib, CullBinManager, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          NodePath, SamplerState, Shader, Texture)
from scipy.spatial import cKDTree

from f1sim.sim.weather import HALF_LANES, LANE_M
from f1sim.track.mesh import MeshData, edge_heights

from .pit_area import pit_area
from .terrain import drawn_height

DEEPEST_MM = 4.0      # deeper water looks the same
LIFT_M = 0.05         # over the painted lines, under the soft shadows of the cars
REFRESH_S = 0.25      # between pictures of the water
BIN, BIN_ORDER = "wet road", 25  # after everything solid, before anything else that is see-through

_VERTEX = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 place;
out vec3 world;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    world = (p3d_ModelMatrix * p3d_Vertex).xyz;
    place = p3d_MultiTexCoord0;
}
"""
NOISE = """
float dice(vec2 p) { p = fract(p * vec2(0.1031, 0.1130)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(dice(i), dice(i + vec2(1, 0)), f.x), mix(dice(i + vec2(0, 1)), dice(i + vec2(1, 1)), f.x), f.y);
}
"""
_FRAGMENT = "#version 130\n" + NOISE + """
uniform sampler2D water;
uniform vec4 eye;      // place of the camera, and how far one can see
uniform vec4 light;    // colour of the sky near the horizon, and drops falling 0..1
uniform vec4 flood;    // of the whole scene: share of floodlight
uniform sampler2D flood_map;
uniform vec4 flood_place;
uniform float clock;
in vec2 place;
in vec3 world;
out vec4 colour;

float rings(vec2 p) {  // one drop in every cell, each at its own moment
    vec2 cell = floor(p);
    float turn = clock * 1.7 + 7.0 * dice(cell), start = floor(turn), age = fract(turn);
    vec2 middle = 0.3 + 0.4 * vec2(dice(cell + start), dice(cell - start + 5.0));
    float away = length(fract(p) - middle);
    return smoothstep(0.07, 0.0, abs(away - 0.32 * age)) * (1.0 - age);
}

void main() {
    float root = texture(water, place).r;
    float depth = root * root * """ + f"{DEEPEST_MM:.1f}" + """;
    vec3 to = eye.xyz - world;
    float far = length(to);
    float near = exp(-far / 45.0);
    float hollow = 0.65 * noise(world.xz * 0.45) + 0.35 * noise(world.xz * 1.9);
    float lying = depth * mix(1.0, 0.35 + 1.3 * hollow, 0.35 + 0.65 * near);
    float dark = 0.66 * lying / (lying + 0.12);
    float film = lying * lying / (lying * lying + 0.20);  // thin water darkens, deep water shines
    float puddle = smoothstep(0.55, 1.6, lying) * smoothstep(0.35, 0.75, hollow);
    float flat_on = clamp(to.y / far, 0.0, 1.0);
    float mirror = 0.04 + 0.90 * pow(1.0 - flat_on, 4.0);
    float shine = mirror * (film * 0.70 + puddle * 0.30);
    float drop = light.a > 0.0 && far < 30.0 ? rings(world.xz * 3.0) * film * light.a * (1.0 - far / 30.0) : 0.0;
    float clear = 1.0 - clamp(far / eye.w, 0.0, 1.0);  // the same haze as on the asphalt below
    colour = vec4(light.rgb * (shine + 0.16 * drop) * clear, dark * clear);
    if (flood.x > 0.0) {   // lamps stand in the water as long streaks towards the camera, broken by its ripples
        vec2 way = normalize(to.xz), aside = vec2(-way.y, way.x);
        float across = dot(world.xz, aside) + 0.7 * (noise(world.xz * 2.3) - 0.5), row = floor(across / 6.5);
        float streak = pow(0.5 + 0.5 * cos(6.2832 * (across / 6.5 + 0.3 * dice(vec2(row, 3.0)))), 9.0);
        float broken = 0.45 + 0.55 * noise(vec2(across * 3.0, dot(world.xz, way) * 0.9));
        float lamps = texture(flood_map, (world.xz - flood_place.xy) * flood_place.zw).r;
        colour.rgb += flood.x * lamps * vec3(0.80, 0.84, 0.90) * streak * broken * (0.25 + 0.75 * shine) * film * pow(1.0 - flat_on, 1.5) * clear * 0.55;
    }
}
"""


def place_on_map(s, lateral, length: float) -> np.ndarray:
    """(N, 2) texture coordinates of places on the circuit; `lateral` is + to the left, as in the simulation."""
    return np.column_stack([np.asarray(s) / length, np.asarray(lateral) / (2 * HALF_LANES * LANE_M) + 0.5])


def encoded(water: np.ndarray) -> bytes:
    """(cells, lanes) mm as one byte each, lane after lane. Roots, so that thin films keep their differences."""
    return (np.sqrt(np.minimum(water, DEEPEST_MM) / DEEPEST_MM) * 255 + 0.5).astype(np.uint8).T.tobytes()


class WetRoad:
    def __init__(self, parent: NodePath, road, water: np.ndarray):
        self.updates, self._age, self._clock = 0, 0.0, 0.0
        self._map = Texture("water")
        self._map.setup2dTexture(*water.shape, Texture.TUnsignedByte, Texture.FLuminance)
        self._map.setWrapU(SamplerState.WM_repeat)
        self._map.setWrapV(SamplerState.WM_clamp)
        self._map.setMinfilter(SamplerState.FT_linear)
        self._map.setMagfilter(SamplerState.FT_linear)
        self.refresh(water)
        if CullBinManager.getGlobalPtr().findBin(BIN) < 0:
            CullBinManager.getGlobalPtr().addBin(BIN, CullBinManager.BTFixed, BIN_ORDER)
        node = GeomNode("wet road")
        for mesh, places in _surfaces(road):
            node.addGeom(_mapped(mesh, places))
        self.path = parent.attachNewNode(node)
        self.path.setShader(Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=_FRAGMENT), 10)
        self.path.setShaderInput("water", self._map)
        self.path.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OOne,
                                                  ColorBlendAttrib.OOneMinusIncomingAlpha))
        self.path.setBin(BIN, 0)
        self.path.setDepthWrite(False)
        self.path.setDepthOffset(1)
        self.path.setTwoSided(True)

    def refresh(self, water: np.ndarray) -> None:
        self._map.setRamImage(encoded(water))
        self.updates += 1

    def show(self, water: np.ndarray, eye: tuple, light: tuple, dt: float) -> None:
        self._age, self._clock = self._age + dt, (self._clock + dt) % 600.0
        if self._age >= REFRESH_S:
            self._age = 0.0
            self.refresh(water)
        self.path.setShaderInputs(eye=eye, light=light, clock=self._clock)


def _mapped(mesh: MeshData, places: np.ndarray) -> Geom:
    data = GeomVertexData("wet road", GeomVertexFormat.getV3t2(), Geom.UHStatic)
    data.uncleanSetNumRows(len(places))
    memoryview(data.modifyArray(0)).cast("B")[:] = np.column_stack([mesh.vertices, places]).astype("<f4").tobytes()
    faces = GeomTriangles(Geom.UHStatic)
    faces.setIndexType(Geom.NTUint32)
    corners = faces.modifyVertices()
    corners.uncleanSetNumRows(mesh.triangles.size)
    memoryview(corners).cast("B")[:] = mesh.triangles.astype("<u4").tobytes()
    geom = Geom(data)
    geom.addPrimitive(faces)
    return geom


def _surfaces(road) -> list[tuple[MeshData, np.ndarray]]:
    """The road, and the pit lane where there is one, each with its place on the map of the water."""
    track = road.track
    closed = lambda a: np.concatenate([a, a[:1]])
    s, n = np.append(track.s, track.length), len(track.s) + 1
    heights = edge_heights(track, drawn_height(road)[0], road.bank)
    edges = [np.column_stack([closed(e)[:, 0], closed(h) + LIFT_M, closed(e)[:, 1]])
             for e, h in zip((track.left, track.right), heights)]
    places = [place_on_map(s, closed(w), track.length) for w in (track.w_left, -track.w_right)]
    i = np.arange(n - 1)
    faces = np.vstack([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + 1 + n, i + n])])
    made = [(MeshData(np.vstack(edges), faces, np.zeros((0, 4))), np.vstack(places))]
    area = pit_area(track)
    return made + [_pit_lane(road, area)] if area else made


def _pit_lane(road, area) -> tuple[MeshData, np.ndarray]:
    """The simulation has no water of its own there: a car in the lane drives in that of the outermost lane of the road."""
    track, mesh = road.track, area.surface(road).mesh
    outside = 4 * len(area.along)  # the rest is the floor of the garages, which have a roof
    vertices = mesh.vertices[:outside] + [0, LIFT_M, 0]
    faces = mesh.triangles[(mesh.triangles < outside).all(axis=1)]
    ground = vertices[:, [0, 2]]
    _, i = cKDTree(track.centre).query(ground)
    s = (track.s[i] + track.length / 2) % track.length - track.length / 2  # the pits lie on both sides of the line
    lateral = np.einsum("ij,ij->i", ground - track.centre[i], track.normal[i])
    return MeshData(vertices, faces, np.zeros((0, 4))), place_on_map(s, lateral, track.length)
