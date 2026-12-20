"""The air behind the cars: faint streaks that flow backwards from each car, brighter where another car uses them.

They show where the simulated slipstream is (race/wake.py); their pattern itself is only decoration.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import GeomNode, GeomTriangles, NodePath, Shader, TransparencyAttrib

from .cameras import ONBOARD
from .timing import SLIPSTREAM_FROM
from .widgets import make_geom

STREAKS, PIECES, LENGTH_M = 22, 8, 26.0
STARTS_M = 2.6             # behind the car's middle
FROM_MPS, FULL_MPS = 35.0, 80.0
FAINT, USED = 0.18, 0.42   # opacity at full speed, and where a car follows in it
SEEN_FROM_M = 260.0        # further away they are not drawn
USED_FROM_M = 150.0        # the simulated slipstream ends there

_VERTEX = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform float flow;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
out float strength;
out float along;
void main() {
    float back = -p3d_Vertex.z;
    vec4 at = p3d_Vertex;
    float phase = p3d_Color.r * 40.0;
    at.x += 0.010 * back * sin(0.45 * back - 9.0 * flow + phase);
    at.y += 0.006 * back * sin(0.60 * back - 11.0 * flow + 2.0 * phase);
    gl_Position = p3d_ModelViewProjectionMatrix * at;
    strength = p3d_Color.a;
    along = 0.16 * back - 5.0 * flow + phase;
}
"""
_FRAGMENT = """#version 130
uniform vec4 p3d_ColorScale;
in float strength;
in float along;
out vec4 colour;
void main() {
    float puff = 0.35 + 0.65 * smoothstep(0.1, 0.9, 0.5 + 0.5 * sin(6.2832 * along));
    colour = vec4(0.93, 0.97, 1.0, p3d_ColorScale.a * strength * puff);
}
"""


def streaks(seed: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, colours, triangles) behind a car at the origin that points along +z. Red holds a streak's phase."""
    rng = np.random.default_rng(seed)
    points, colours, faces = [], [], []
    back = np.linspace(0, 1, PIECES + 1)
    for k in range(STREAKS):
        x, y = rng.uniform(-0.95, 0.95), rng.uniform(0.25, 1.15)
        start, long = STARTS_M + rng.uniform(0, 5), LENGTH_M * rng.uniform(0.55, 1.0)
        z = -(start + back * (long - start))
        wide = 0.016 + 0.03 * back
        for across in ((1.0, 0.0), (0.0, 1.0)):  # a flat and an upright band, so it is seen from every side
            base = sum(len(p) for p in points)
            middle = np.column_stack([x * (1 + 0.35 * back), y + 0.15 * back, z])
            side = np.column_stack([wide * across[0], wide * across[1], np.zeros(len(z))])
            points.append(np.vstack([middle - side, middle + side]))
            alpha = np.minimum(back * 6, 1) * (1 - back) ** 1.2
            colours.append(np.tile(np.column_stack([np.full_like(alpha, k / STREAKS), alpha, alpha, alpha]), (2, 1)))
            i, n = np.arange(PIECES), PIECES + 1
            faces.append(base + np.vstack([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + 1 + n, i + n])]))
    return np.vstack(points), np.vstack(colours), np.vstack(faces)


def car_ahead(s: np.ndarray, car: int, length: float, active: np.ndarray) -> int | None:
    """The nearest car in front of `car` whose slipstream can reach it."""
    gap = (s - s[car]) % length
    gap = np.where(active & (np.arange(len(s)) != car) & (gap > 0), gap, np.inf)
    nearest = int(np.argmin(gap))
    return nearest if gap[nearest] < USED_FROM_M else None


def opacity(speed: np.ndarray, distance: np.ndarray, used_by: int | None, hidden: int | None) -> np.ndarray:
    """Of every car's streaks. `used_by`: the car whose air the followed one is using. `hidden`: one not to draw."""
    share = np.clip((speed - FROM_MPS) / (FULL_MPS - FROM_MPS), 0, 1)
    shown = np.where(distance < SEEN_FROM_M, FAINT * share, 0.0)
    if used_by is not None:
        shown[used_by] = USED * max(share[used_by], 0.3)
    if hidden is not None:
        shown[hidden] = 0.0
    return shown


class Wakes:
    """One set of streaks per car, hung on the car's own node."""

    def __init__(self, cars: list[NodePath]):
        points, colours, faces = streaks()
        node = GeomNode("streaks")
        node.addGeom(make_geom(points, colours, faces, GeomTriangles))
        shader = Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=_FRAGMENT)
        self.paths, self._flow = [], 0.0
        for car in cars:
            path = car.attachNewNode("wake")
            path.attachNewNode(node)
            path.setShader(shader, 10)
            path.setShaderInput("flow", 0.0)
            path.setTransparency(TransparencyAttrib.MAlpha)
            path.setDepthWrite(False)
            path.setTwoSided(True)
            path.hide()
            self.paths.append(path)

    def show(self, shown: np.ndarray, dt: float) -> None:
        self._flow = (self._flow + dt) % 200.0
        for path, alpha in zip(self.paths, shown):
            if alpha < 0.01:
                path.hide()
                continue
            path.show()
            path.setAlphaScale(float(alpha))
            path.setShaderInput("flow", self._flow)


def draw_wakes(view, pose: np.ndarray, dt: float) -> None:
    """Of every car in a RaceView, once its camera has been placed."""
    sim, car = view.sim, view.followed
    tow = view.session.telemetry.latest(car).get("tow", 0.0)
    used = car_ahead(sim.s, car, view.track.length, ~sim.off) if tow > SLIPSTREAM_FROM else None
    away = np.hypot(pose[:, 0] - view.shot.position[0], pose[:, 1] - view.shot.position[2])
    view.wakes.show(opacity(sim.v, away, used, car if view.view == ONBOARD else None), dt)
