"""The safety car in the picture: a sports coupe with orange lights on its roof, where race control says it is.

It is no car of the simulation: race/control.py moves a place and a speed, and nothing can hit it. While that place is
known it is drawn there; when race control takes it in, it is still seen driving into the pit lane. Its shape is that of no
particular make [E]; it carries no maker's name.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import SamplerState, TransparencyAttrib
from ursina import Entity, Texture

from f1sim.race.control import SAFETY_CAR
from f1sim.race.pitlane import pit_lane

from . import car_body as made_of
from .car_shape import Solid, body, box, flat_edges, join, mirrored, moved, plate, rod, turned
from .emblems import lettering
from .shapes import quads

LENGTH_M, WIDTH_M, WHEELBASE_M, TRACK_M, WHEEL_WIDE_M = 4.55, 1.98, 2.70, 1.68, 0.28   # near those of the coupes in use [E]
FLASH_HZ = 2.6
BODY_RGB, TRIM_RGB = (0.02, 0.30, 0.24), (0.76, 0.93, 0.10)
IN_LANE_S = 14.0           # how long it is still seen after race control has taken it in
GONE_M = 260.0             # from the pit entry, by then it is parked

PAINT, CARBON, GLASS, HOLE, LAMP, TAIL, BEACON = (made_of.PAINT, made_of.CARBON, made_of.VISOR, made_of.HOLE, made_of.HEADLIGHT, made_of.TAIL_LED,
                                                made_of.BEACON)


def hubs() -> np.ndarray:
    """(4, 3) middles of its wheels: front left, front right, rears."""
    return np.array([(side * TRACK_M / 2 + side * 0.03, made_of.WHEEL_RADIUS_M, z) for z in (WHEELBASE_M / 2 + 0.05, 0.05 - WHEELBASE_M / 2) for side in (-1, 1)])


@lru_cache(maxsize=1)
def solids() -> tuple[Solid, Solid]:
    """(shell, wheels), as car_mesh.car_solids has them. x right, y up, z forward from the middle."""
    # z, x, y, half width, up, down, power up, power down
    lower = [(-2.22, 0, 0.60, 0.78, 0.26, 0.24, 3.2, 3), (-2.12, 0, 0.58, 0.90, 0.34, 0.33, 3.6, 4), (-1.55, 0, 0.56, 0.985, 0.38, 0.38, 3.0, 6),
             (-1.0, 0, 0.55, 0.965, 0.36, 0.40, 3.4, 7), (-0.2, 0, 0.54, 0.945, 0.35, 0.41, 3.8, 7), (0.6, 0, 0.54, 0.95, 0.34, 0.41, 3.6, 7),
             (1.38, 0, 0.53, 0.98, 0.33, 0.38, 2.8, 6), (1.95, 0, 0.49, 0.93, 0.25, 0.34, 2.8, 5), (2.22, 0, 0.44, 0.80, 0.18, 0.28, 3, 4), (2.30, 0, 0.42, 0.62, 0.12, 0.22, 3, 4)]
    cabin = [(-1.95, 0, 0.84, 0.50, 0.08, 0.08, 2.4, 2), (-1.45, 0, 0.84, 0.66, 0.26, 0.10, 2.6, 2), (-0.80, 0, 0.84, 0.74, 0.385, 0.10, 2.9, 2), (-0.20, 0, 0.84, 0.755, 0.420, 0.10, 3.0, 2),
             (0.25, 0, 0.84, 0.75, 0.375, 0.10, 2.9, 2), (0.70, 0, 0.84, 0.72, 0.21, 0.10, 2.6, 2), (1.10, 0, 0.84, 0.64, 0.04, 0.08, 2.4, 2)]
    roof = [(-1.38, 0, 0.90, 0.52, 0.226, 0.0, 2.7, 2), (-0.80, 0, 0.90, 0.60, 0.337, 0.0, 3.0, 2), (-0.20, 0, 0.90, 0.61, 0.371, 0.0, 3.2, 2), (0.16, 0, 0.90, 0.60, 0.342, 0.0, 3.0, 2)]
    parts = [body(lower, 40, 34, PAINT), body(cabin, 32, 22, GLASS), body(roof, 24, 10, PAINT)]
    for side in (-1, 1):
        parts += _side(side)
    parts += [box((0, 0.36, 2.285), (0.80, 0.20, 0.06), HOLE), box((0, 0.20, 2.22), (1.55, 0.05, 0.22), CARBON), box((0, 0.24, -2.18), (1.30, 0.16, 0.16), CARBON),
              box((0, 0.80, -2.19), (1.30, 0.022, 0.05), TAIL), *_spoiler(), *_beacons()]
    shell = join(parts)
    wheels = []
    for k in range(4):
        part = _wheel(1 + k)
        wheels.append(mirrored(part) if k % 2 == 0 else part)
    return shell, join(wheels)


def _side(side: int) -> list[Solid]:
    """Arches, lamps, mirror, sill and windows of one side."""
    made = []
    for z in (WHEELBASE_M / 2 + 0.05, 0.05 - WHEELBASE_M / 2):
        arch = turned([(0.0, 0.0), (0.0, 0.405), (0.0, 0.405), (-0.10, 0.415)], 28, HOLE)
        rim = turned([(-0.03, 0.43), (0.012, 0.425), (0.012, 0.402), (-0.06, 0.400)], 28, PAINT)
        for ring in map(_tucked_in, (arch, rim)):
            made.append(moved(ring if side > 0 else mirrored(ring), (side * 0.972, made_of.WHEEL_RADIUS_M + 0.01, z)))
    made += [box((side * 0.72, 0.60, 2.10), (0.30, 0.07, 0.16), LAMP), box((side * 0.74, 0.76, -2.14), (0.34, 0.07, 0.08), TAIL),
             body([(0.40, side * 1.05, 0.94, 0.10, 0.055, 0.055, 3, 3), (0.52, side * 1.04, 0.94, 0.09, 0.05, 0.05, 2.6, 2.6), (0.58, side * 1.03, 0.94, 0.04, 0.02, 0.02, 2, 2)], 12, 4, PAINT),
             rod([(side * 0.80, 0.86, 0.50), (side * 0.98, 0.92, 0.47)], 0.03, 0.012, 6, CARBON),
             box((side * 0.955, 0.20, 0.0), (0.06, 0.09, 1.75), CARBON), box((side * 0.45, 0.24, -2.27), (0.10, 0.07, 0.06), made_of.METAL)]
    return made


def _tucked_in(ring: Solid) -> Solid:
    """An arch: the part of the ring below the axle goes inside the body, which is narrower there."""
    low = np.clip(-ring.vertices[:, 1:2] / 0.12, 0, 1)
    inside = ring.vertices - low * (0.22, 0.0, 0.0)
    return ring._replace(vertices=np.column_stack([inside[:, 0], np.maximum(inside[:, 1], -0.14), inside[:, 2]]))


def _spoiler() -> list[Solid]:
    legs = [plate([(-2.10, 0.90), (-1.98, 0.90), (-2.05, 1.13), (-2.13, 1.13)], side * 0.52, 0.02, CARBON) for side in (-1, 1)]
    return [box((0, 1.14, -2.10), (1.62, 0.022, 0.24), CARBON), *legs]


def _beacons() -> list[Solid]:
    """The bar on the roof with its orange lights, two pairs."""
    bar = [box((0, 1.305, -0.42), (1.02, 0.045, 0.20), CARBON), box((0, 1.275, -0.42), (0.70, 0.05, 0.14), CARBON)]
    lights = [flat_edges(np.array([[(x - 0.10, 1.328, z), (x + 0.10, 1.328, z), (x + 0.085, 1.395, z), (x - 0.085, 1.395, z)] for z in (-0.51, -0.33)]), BEACON)
              for x in (-0.38, -0.14, 0.14, 0.38)]
    return bar + lights


def _wheel(part: int) -> Solid:
    w, r, rim = WHEEL_WIDE_M / 2, made_of.WHEEL_RADIUS_M, 0.255
    tyre = [(-w + 0.01, rim), (-w, rim + 0.03), (-w + 0.004, r - 0.04), (-w + 0.03, r), (w - 0.03, r), (w - 0.004, r - 0.04), (w, rim + 0.03), (w - 0.01, rim)]
    face = [(w - 0.01, rim), (w - 0.03, rim - 0.02), (w - 0.05, 0.10), (w - 0.03, 0.05), (w - 0.03, 0.0)]
    return join([turned(tyre, 32, made_of.TYRE, part), turned(face, 32, made_of.RIM, part), turned([(-w + 0.03, 0.0), (-w + 0.03, rim)], 24, CARBON, part)])


@lru_cache(maxsize=1)
def words_picture() -> Texture:
    made = Texture(lettering("SAFETY CAR", (1024, 128), tuple(int(255 * v) for v in TRIM_RGB)), filtering="mipmap")
    made._texture.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    made._texture.setWrapU(SamplerState.WM_clamp)
    return made


def words() -> tuple:
    """Where SAFETY CAR stands on it: both doors, the bonnet and the tail; the mesh and its uvs."""
    door = lambda side: [(side * 0.972, 0.50, -side * 0.72), (side * 0.972, 0.50, side * 0.72), (side * 0.950, 0.68, side * 0.72), (side * 0.950, 0.68, -side * 0.72)]
    tail = [(-0.62, 0.53, -2.262), (0.62, 0.53, -2.262), (0.62, 0.68, -2.255), (-0.62, 0.68, -2.255)]
    bonnet = [(0.50, 0.800, 1.86), (-0.50, 0.800, 1.86), (-0.50, 0.878, 1.52), (0.50, 0.878, 1.52)]
    corners = np.array([door(1), door(-1), tail, bonnet], float)
    return quads(corners, (1.0, 1.0, 1.0)), np.tile([(0, 0), (1, 0), (1, 1), (0, 1.0)], (len(corners), 1))


class SafetyCar:
    """`pose` is where it is drawn: x, y, height, heading, climb, lean; None while it is not on the road."""

    def __init__(self, view):
        from .cars import plain_model
        from .scenery import to_entity
        self.view, self.control = view, getattr(view.session, "control", None)
        self.pose = self._before = self._now = None
        self._clock, self._since, self._speed, self._in_lane = 0.0, None, 0.0, None
        self.model: Entity | None = None
        if self.control is None:
            return
        self.model = plain_model(solids(), (BODY_RGB, TRIM_RGB), hubs(), LENGTH_M, WIDTH_M)
        mesh, uvs = words()
        self.words = to_entity(mesh, 1, uvs=uvs, texture=words_picture(), parent=self.model)
        self.words.setShader(self.words.shader._shader, 6)      # over that of the car, which it hangs on
        self.words.setTransparency(TransparencyAttrib.MAlpha)
        self.words.setDepthOffset(2)
        self.model.enabled = False
        line = getattr(view.session, "racing_line", None)
        self._offset = (lambda s: 0.0) if line is None else lambda s: float(np.interp(s, line.station_s, line.offset, period=view.track.length))
        try:
            self._lane = pit_lane(view.track)
        except ValueError:
            self._lane = None

    def after_step(self) -> None:
        """Read race control once after every step of the simulation, which it never changes."""
        if self.control is None:
            return
        s, dt = self.control.safety_car_s, self.view.sim.dt
        self._before = self._now
        if np.isfinite(s):
            self._speed, self._in_lane, self._now = float(self.control._sc_v), None, self._on_road(s)
            return
        if self._now is None:
            return
        self._in_lane = 0.0 if self._in_lane is None else self._in_lane + dt
        self._now = self._to_the_pits(self._in_lane)

    def _on_road(self, s: float) -> np.ndarray:
        view, offset = self.view, self._offset(s)
        x, y, heading = view.track.pose_at(s, offset)
        height, slope, tilt = (np.interp(s, view.track.s, a, period=view.track.length) for a in (view.height, view.slope, view.tilt))
        ahead = self._offset((s + 4.0) % view.track.length)
        turn = np.arctan2(ahead - offset, 4.0)
        return np.array([x, y, height + offset * tilt, heading + turn, slope, tilt])

    def _to_the_pits(self, t: float) -> np.ndarray | None:
        lane = self._lane
        if lane is None or t > IN_LANE_S:
            return None
        d = min(self._speed, 28.0) * t
        if d > min(GONE_M, lane.length * 0.7):
            return None
        x, y, heading = (float(v) for v in lane.pose_at(d))
        s = float(lane.track_s_at(d))
        share = float(np.clip(d / max(lane.fade, 1.0), 0, 1))
        road = self._on_road(s)
        share = share * share * (3 - 2 * share)
        return np.array([road[0] + share * (x - road[0]), road[1] + share * (y - road[1]), road[2], road[3] + share * _turned(heading - road[3]), road[4], 0.0])

    def draw(self, blend: float, dt: float) -> None:
        if self.model is None:
            return
        if self._now is None:
            self.pose, self.model.enabled = None, False
            return
        start = self._now if self._before is None or np.hypot(*(self._now[:2] - self._before[:2])) > 20 else self._before
        pose = start + blend * (self._now - start)
        pose[3] = start[3] + blend * _turned(self._now[3] - start[3])
        self.pose, self.model.enabled = pose, True
        self._clock = (self._clock + dt) % 60.0
        self.model.pose(*pose, 0.0)
        self.model.live(self._speed, dt, beacon=flash(self._clock) if self.lights_on else 0.0, lamp=0.35)

    @property
    def lights_on(self) -> bool:
        """They go out when it comes in at the end of the lap [R] B5.13.6."""
        return self.control.state == SAFETY_CAR


def flash(clock: float) -> float:
    """-1 the left pair shines .. +1 the right pair."""
    return 1.0 if (clock * FLASH_HZ) % 1.0 < 0.5 else -1.0


def _turned(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
