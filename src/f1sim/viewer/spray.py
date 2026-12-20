"""Water thrown up behind the cars: a cloud of soft puffs per car, thicker with speed and with the water under its tyres.

Speed and water come from the simulation. The shape of the cloud, and that it hides what is behind it, are decoration:
simulated drivers see through it.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (GeomNode, GeomTriangles, NodePath, OmniBoundingVolume, PTA_LVecBase4f, Shader,
                          TransparencyAttrib)

from .widgets import make_geom

PUFFS = 72
FROM_MPS, FULL_MPS = 12.0, 80.0
HALF_DEPTH_MM = 0.25       # water with which the cloud is half as thick as it can get [E]
LASTS_S = 1.1              # how long a puff is seen [E]
LEFT_BEHIND = 0.75         # share of the car's speed at which puffs fall back; the rest is air dragged along [E]
SEEN_FROM_M = 700.0
TIGHTEST = 1 / 15          # 1/m, largest bend of the cloud
SETTLE_S = 0.25            # the depth changes from patch to patch, the cloud more slowly
LEAST = 0.01               # thinner clouds are not drawn

_VERTEX = """#version 130
uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
uniform vec4 places[CARS];  // of each car, and how thick its cloud is
uniform vec4 ahead[CARS];   // where it points, and the length of its cloud
uniform vec4 ways[CARS];    // bend of the cloud, how far its puffs have moved on, and m: nearer puffs than this fade
in vec4 p3d_Vertex;   // corner of the puff, and -1..1 for its side
in vec4 p3d_Color;    // three random numbers, and the car
out vec2 corner;
out float strength;
out float high;
out float far;
out float seed;
void main() {
    int car = int(p3d_Color.a * 255.0 + 0.5);
    float thick = places[car].w, bend = ways[car].x, close = ways[car].z;
    if (thick <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
    float age = fract(p3d_Color.r + ways[car].y);
    float back = 1.7 + age * ahead[car].w;
    float side = p3d_Vertex.z;
    vec3 middle = vec3(side * (0.80 + 1.0 * age) - 0.5 * bend * back * back,
                       0.22 + (0.5 + 1.9 * p3d_Color.g) * pow(age, 0.6) * (0.35 + 0.65 * thick), -back);
    float size = mix(0.30, 1.8 + 1.4 * p3d_Color.b, pow(age, 0.6));
    vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), ahead[car].xyz));
    vec3 world = places[car].xyz + right * middle.x + vec3(0.0, middle.y, 0.0) + ahead[car].xyz * middle.z;
    vec4 seen = p3d_ModelViewMatrix * vec4(world, 1.0);
    far = length(seen.xyz);
    seen.xy += p3d_Vertex.xy * size * vec2(1.15, 0.9);
    gl_Position = p3d_ProjectionMatrix * seen;
    corner = p3d_Vertex.xy;
    high = middle.y + p3d_Vertex.y * size * 0.9;
    strength = thick * smoothstep(0.0, 0.06, age) * pow(1.0 - age, 1.4) * smoothstep(0.25 * close, close, far);
    seed = p3d_Color.g * 37.0 + p3d_Color.b * 11.0;
}
"""
_FRAGMENT = """#version 130
uniform vec4 light;   // colour of the sky near the horizon
uniform vec4 eye;     // w: how far one can see
in vec2 corner;
in float strength;
in float high;
in float far;
in float seed;
out vec4 colour;
void main() {
    float round = max(1.0 - dot(corner, corner), 0.0);
    float lumps = 0.72 + 0.28 * sin(corner.x * 4.1 + seed) * sin(corner.y * 5.3 - 1.7 * seed);
    float alpha = min(0.85 * strength * round * lumps, 0.75) * round * smoothstep(-0.05, 0.45, high);
    colour = vec4(min(light.rgb * (1.16 + 0.12 * corner.y), 1.0), alpha * (1.0 - clamp(far / eye.w, 0.0, 1.0)));
}
"""


def strength(speed: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """0..1, how thick the cloud behind each car is."""
    fast = np.clip((np.abs(speed) - FROM_MPS) / (FULL_MPS - FROM_MPS), 0, 1)
    return fast * np.maximum(depth, 0) / (np.maximum(depth, 0) + HALF_DEPTH_MM)


def puffs(seed: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, colours, triangles) of one cloud, which the shader puts in place."""
    rng = np.random.default_rng(seed)
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=float)
    side = np.where(np.arange(PUFFS) % 4 < 3, rng.choice([-1, 1], PUFFS) * rng.uniform(0.75, 1.1, PUFFS),  # off the wheels
                    rng.uniform(-0.6, 0.6, PUFFS))                                                       # and the floor
    points = np.column_stack([np.tile(corners, (PUFFS, 1)), np.repeat(side, 4)])
    random = np.column_stack([rng.permutation(PUFFS) / PUFFS, rng.random((PUFFS, 2)), np.ones(PUFFS)])
    base = np.arange(PUFFS)[:, None] * 4
    return points, np.repeat(random, 4, axis=0), np.vstack([base + [0, 1, 2], base + [0, 2, 3]])


def clouds(cars: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One cloud for each car, all in one mesh; the last colour holds the car's number."""
    points, random, faces = puffs()
    numbered = [np.column_stack([random[:, :3], np.full(len(random), c / 255)]) for c in range(cars)]
    return np.tile(points, (cars, 1)), np.vstack(numbered), np.vstack([faces + c * len(points) for c in range(cars)])


class Spray:
    """The clouds of all cars, drawn in one go: one by one they cost 3 ms with a full grid in sight."""

    def __init__(self, parent: NodePath, cars: int):
        node = GeomNode("spray")
        node.addGeom(make_geom(*clouds(cars), GeomTriangles))
        node.setBounds(OmniBoundingVolume())  # the shader moves the points: the library cannot know
        node.setFinal(True)
        self.path = parent.attachNewNode(node)
        self.path.setShader(Shader.make(Shader.SL_GLSL, vertex=_VERTEX.replace("CARS", str(cars)), fragment=_FRAGMENT), 10)
        self.path.setTransparency(TransparencyAttrib.MAlpha)
        self.path.setDepthWrite(False)
        self.path.setTwoSided(True)
        self.path.setBin("fixed", -1)
        self.path.hide()
        self._arrays = {name: PTA_LVecBase4f.emptyArray(cars) for name in ("places", "ahead", "ways")}
        self._thick, self._bend = np.zeros(cars), np.zeros(cars)
        self._flow = np.linspace(0, 1, cars, endpoint=False)

    def show(self, pose, speed, depth, bend, away, eye: tuple, light: tuple, own: int | None, dt: float) -> None:
        """Arrays hold one value per car. `bend`: 1/m, + to the left. `own`: the car that the camera is behind or in."""
        follow = 1 - np.exp(-dt / SETTLE_S)
        self._thick += follow * (strength(speed, depth) - self._thick)
        self._bend += follow * (np.clip(bend, -TIGHTEST, TIGHTEST) - self._bend)
        self._flow = (self._flow + dt / LASTS_S) % 1.0
        drawn = np.where((self._thick > LEAST) & (away < SEEN_FROM_M), self._thick, 0.0)
        if not drawn.any():
            self.path.hide()
            return
        x, y, height, heading, climb = pose[:, :5].T
        close = np.where(np.arange(len(speed)) == own, 14.0, 5.0)
        values = {"places": (x, height, y, drawn),
                  "ahead": (np.cos(heading), climb, np.sin(heading), np.abs(speed) * LASTS_S * LEFT_BEHIND),
                  "ways": (self._bend, self._flow, close, np.zeros(len(speed)))}
        for name, columns in values.items():
            memoryview(self._arrays[name]).cast("B")[:] = np.column_stack(columns).astype("<f4").tobytes()
        self.path.setShaderInputs(**self._arrays, light=light, eye=eye)
        self.path.show()
