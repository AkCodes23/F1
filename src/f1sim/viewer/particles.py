"""Tyre smoke, dust and sparks. Each puff or spark is written into the mesh once, when it is born; the shader moves it, lets
it grow and fade. So a frame costs nothing where nothing smokes.

When there is any comes from the simulation (car_state.py); how it looks is decoration [E].
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (ColorBlendAttrib, Geom, GeomNode, GeomTriangles, GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat, InternalName,
                          NodePath, OmniBoundingVolume, Shader, TransparencyAttrib)

from .light_shader import with_light

SMOKE_S, SPARK_S = 1.7, 0.55           # how long one is seen
SMOKE_PER_S, SPARKS_PER_S = 34.0, 170.0  # from one tyre, and from one car, at full strength
SEEN_FROM_M = 420.0
NOT_YET = -1000.0                      # born long ago: not drawn
LONGEST_CLOCK_S = 3000.0               # after that the clock starts again, before its fractions get coarse
SMOKE_RGB, DUST_RGB = (0.86, 0.86, 0.88), (0.62, 0.50, 0.34)

_VERTEX = """#version 140
uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
uniform vec4 clock;       // now, how long one lasts, 1 for sparks, and how much further the lens sees than a normal one
in vec4 p3d_Vertex;       // where it was born, and when
in vec4 moving;           // m/s, and its size or strength
in vec4 look;             // corner -1..1, and its colour in the last two: 0 smoke .. 1 dust; a random number
out vec2 corner;
out float age;
out float dust;
out float strength;
out vec3 from_eye;
out vec3 world;
void main() {
    float old = clock.x - p3d_Vertex.w;
    age = old / clock.y; corner = look.xy; dust = look.z; strength = moving.w;
    if (age < 0.0 || age >= 1.0) { gl_Position = vec4(0.0, 0.0, 9.0, 1.0); return; }
    vec4 seen;
    if (clock.z > 0.5) {                                   // a streak along its way
        vec3 now = moving.xyz * (1.0 - 0.35 * old) - vec3(0.0, 9.81 * old, 0.0);
        world = p3d_Vertex.xyz + moving.xyz * old * (1.0 - 0.17 * old) - vec3(0.0, 4.9 * old * old, 0.0);
        world.y = max(world.y, p3d_Vertex.y - 0.05);
        seen = p3d_ModelViewMatrix * vec4(world, 1.0);
        vec3 way = mat3(p3d_ModelViewMatrix) * now * 0.012;
        vec3 side = normalize(cross(way, seen.xyz) + vec3(1e-5, 0.0, 0.0)) * max(0.010, 0.0009 * length(seen.xyz) / clock.w);
        seen.xyz += way * corner.y + side * corner.x;
    } else {
        float slow = (1.0 - exp(-2.2 * old)) / 2.2;        // the air stops it
        world = p3d_Vertex.xyz + moving.xyz * slow + vec3(0.0, 0.55 * old * old, 0.0);
        seen = p3d_ModelViewMatrix * vec4(world, 1.0);
        float size = 0.35 + 2.3 * pow(age, 0.65) * (0.6 + 0.4 * strength), turn = look.w * 6.28 + old * (look.w - 0.5), c = cos(turn), s = sin(turn);
        seen.xy += mat2(c, s, -s, c) * corner * size;
    }
    from_eye = seen.xyz;
    gl_Position = p3d_ProjectionMatrix * seen;
}
"""
_FRAGMENT = """#version 140
uniform vec4 clock;
in vec2 corner;
in float age;
in float dust;
in float strength;
in vec3 from_eye;
in vec3 world;
out vec4 colour;
void main() {
    float round = max(1.0 - dot(corner, corner), 0.0), far = length(from_eye);
    if (clock.z > 0.5) {
        float along = 0.5 + 0.5 * corner.y;
        vec3 hot = mix(vec3(1.0, 0.36, 0.08), vec3(1.0, 0.80, 0.45), along * (1.0 - age));
        colour = vec4(hot * (1.0 - corner.x * corner.x) * along * (1.0 - age) * exp(-2.3 * far / fog_end) * 1.5, 1.0);
        return;
    }
    float lumps = 0.75 + 0.25 * sin(corner.x * 5.1 + strength * 40.0) * sin(corner.y * 4.3 - strength * 23.0);
    float thick = round * round * lumps * strength * smoothstep(0.0, 0.05, age) * pow(1.0 - age, 1.6) * 0.62;
    vec3 albedo = mix(SMOKE, DUST, dust);
    vec3 light = albedo * (sun_rgb * mix(0.34, 0.60 * flood_at(world.xz), flood.x) + vec3(dot(sky_rgb, vec3(0.33))) * 1.05);
    colour = vec4(in_haze(on_film(light), far), thick * smoothstep(0.4, 3.0, far));
}
"""


def _format() -> GeomVertexFormat:
    array = GeomVertexArrayFormat()
    array.addColumn(InternalName.getVertex(), 4, Geom.NTFloat32, Geom.CPoint)
    for name in ("moving", "look"):
        array.addColumn(InternalName.make(name), 4, Geom.NTFloat32, Geom.COther)
    made = GeomVertexFormat()
    made.addArray(array)
    return GeomVertexFormat.registerFormat(made)


class Cloud:
    """Room for `count` of them; the oldest makes way for the next."""

    def __init__(self, parent: NodePath, name: str, count: int, lasts: float, sparks: bool):
        self.count, self.lasts, self.sparks, self._next, self.born = count, lasts, sparks, 0, 0
        self.rows = np.zeros((count, 4, 12), dtype="<f4")
        self.rows[:, :, 3] = NOT_YET
        self.rows[:, :, 8:10] = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        self._data = GeomVertexData(name, _format(), Geom.UHDynamic)
        self._data.uncleanSetNumRows(4 * count)
        faces = GeomTriangles(Geom.UHStatic)
        base = np.arange(count)[:, None] * 4
        for a, b, c in np.vstack([base + [0, 1, 2], base + [0, 2, 3]]).tolist():
            faces.addVertices(a, b, c)
        geom = Geom(self._data)
        geom.addPrimitive(faces)
        node = GeomNode(name)
        node.addGeom(geom)
        node.setBounds(OmniBoundingVolume())
        node.setFinal(True)
        self._node, self.path = node, parent.attachNewNode(node)
        vector = lambda rgb: "vec3(" + ", ".join(f"{v ** 2.2:.4f}" for v in rgb) + ")"
        self.path.setShader(Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=with_light(_FRAGMENT.replace("SMOKE", vector(SMOKE_RGB)).replace("DUST", vector(DUST_RGB)))), 10)
        if sparks:
            self.path.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OOne, ColorBlendAttrib.OOne))
        else:
            self.path.setTransparency(TransparencyAttrib.MAlpha)
        self.path.setDepthWrite(False)
        self.path.setTwoSided(True)
        self.path.setBin("fixed", -2)
        self.path.hide()
        self._write()
        self._last = NOT_YET

    def add(self, now: float, places: np.ndarray, speeds: np.ndarray, strength: np.ndarray, kind: np.ndarray, random: np.ndarray) -> None:
        n = min(len(places), self.count)
        if not n:
            return
        at = (self._next + np.arange(n)) % self.count
        self._next = int((self._next + n) % self.count)
        self.rows[at, :, 0:3], self.rows[at, :, 3] = places[:n, None], now
        self.rows[at, :, 4:7], self.rows[at, :, 7] = speeds[:n, None], strength[:n, None]
        self.rows[at, :, 10], self.rows[at, :, 11] = kind[:n, None], random[:n, None]
        self._write()
        self._last, self.born = now, self.born + n

    def _write(self) -> None:
        data = self._node.modifyGeom(0).modifyVertexData()
        memoryview(data.modifyArray(0)).cast("B")[:] = self.rows.tobytes()

    def show(self, now: float, zoom: float) -> None:
        if now - self._last > self.lasts:
            self.path.hide()
            return
        self.path.show()
        self.path.setShaderInput("clock", (float(now), self.lasts, float(self.sparks), float(zoom)))


class Particles:
    def __init__(self, parent: NodePath, state, hubs: np.ndarray, most: int):
        """`state`: a CarState. `hubs`: (4, 3) of the wheels on a car. `most`: puffs, and sparks, at one time."""
        self.root = parent.attachNewNode("particles")
        self.state, self._hubs, self.now = state, np.asarray(hubs), 0.0
        self.smoke, self.sparks = Cloud(self.root, "smoke", most, SMOKE_S, False), Cloud(self.root, "sparks", most, SPARK_S, True)
        self._due = np.zeros((state.sim.n_cars, 6))      # part of the next puff of each wheel, of dust, and of a spark
        self._rng = np.random.default_rng(3)             # its own: the simulation's chance is not touched

    def draw(self, pose: np.ndarray, eye, dt: float, zoom: float = 1.0) -> None:
        if self.now > LONGEST_CLOCK_S:
            self.now, self.smoke.rows[:, :, 3], self.sparks.rows[:, :, 3] = 0.0, NOT_YET, NOT_YET
        self.now += dt
        near = np.hypot(pose[:, 0] - eye[0], pose[:, 1] - eye[2]) < SEEN_FROM_M * max(zoom, 1.0)
        rates = np.column_stack([self.state.smoke() * SMOKE_PER_S, self.state.dust() * 2.2 * SMOKE_PER_S, self.state.sparks() * SPARKS_PER_S])
        self._due = np.where(near[:, None], self._due + rates * min(dt, 0.1), 0.0)
        whole = np.floor(self._due).astype(int)
        self._due -= whole
        if whole[:, :5].any():
            self._puff(pose, whole[:, :5], rates)
        if whole[:, 5].any():
            self._spark(pose, whole[:, 5])
        self.smoke.show(self.now, zoom)
        self.sparks.show(self.now, zoom)

    def _axes(self, pose, cars):
        heading, climb = pose[cars, 3], pose[cars, 4]
        ahead = np.column_stack([np.cos(heading), climb, np.sin(heading)])
        return ahead, np.column_stack([np.sin(heading), np.zeros(len(cars)), -np.cos(heading)])

    def _puff(self, pose, whole, rates) -> None:
        cars, source = np.nonzero(whole)
        times = whole[cars, source]
        cars, source = np.repeat(cars, times), np.repeat(source, times)
        n, rng = len(cars), self._rng
        dusty = source == 4
        wheel = np.where(dusty, rng.integers(4, size=n), source)
        ahead, right = self._axes(pose, cars)
        x, y, height = pose[cars, 0], pose[cars, 1], pose[cars, 2]
        hub = self._hubs[wheel]
        at = np.column_stack([x, height + 0.10, y]) + right * hub[:, :1] + ahead * (hub[:, 2:] - 0.30)
        speed = ahead * (self.state.sim.v[cars] * rng.uniform(0.10, 0.45, n))[:, None] + rng.normal(0, 0.7, (n, 3)) + (0, 0.7, 0)
        full = np.where(dusty, SMOKE_PER_S * 2.2, SMOKE_PER_S)
        self.smoke.add(self.now, at, speed, np.clip(0.35 + 0.65 * rates[cars, source] / full, 0, 1) * rng.uniform(0.8, 1.0, n), dusty * 1.0, rng.random(n))

    def _spark(self, pose, count) -> None:
        cars = np.repeat(np.arange(len(count)), count)
        n, rng = len(cars), self._rng
        ahead, right = self._axes(pose, cars)
        at = np.column_stack([pose[cars, 0], pose[cars, 2] + 0.03, pose[cars, 1]]) + right * rng.uniform(-0.22, 0.22, (n, 1)) + ahead * rng.uniform(-2.6, -0.8, (n, 1))
        speed = ahead * (self.state.sim.v[cars] * rng.uniform(0.35, 0.85, n))[:, None] + right * rng.normal(0, 1.8, (n, 1)) + np.column_stack([0 * at[:, 0], rng.exponential(1.9, n), 0 * at[:, 0]])
        self.sparks.add(self.now, at, speed, np.ones(n), np.zeros(n), rng.random(n))
