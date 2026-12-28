"""Cars that are out of the race leave the picture: a lorry drives up behind the barrier, its crane lifts the car off the road
and over the fence onto its bed, and it drives away. When and where: recovery_plan.py. It reads the race and never changes it.
"""
from __future__ import annotations

import numpy as np
from ursina import Entity, destroy

from f1sim.race.race import CLEARED_AFTER_S

from . import world_shader as made_of
from .cameras import car_axes
from .car_shadow import NOWHERE
from .recovery_plan import BED_M, GONE_S, LORRY_M, PIVOT_M, STILL_MPS, Roadside, Scene, late, moment
from .shapes import at, boxes, merge, quads

CAB, STEEL, DARK, GLASS, TYRE, CRANE, WHITE, RED = ((0.93, 0.93, 0.91), (0.50, 0.52, 0.55), (0.13, 0.13, 0.15), (0.05, 0.07, 0.10), (0.05, 0.05, 0.055),
                                                    (0.96, 0.62, 0.05), (0.92, 0.92, 0.92), (0.75, 0.08, 0.07))
AMBER, FLASH_HZ = (1.0, 0.45, 0.03), 1.8
BOOM_M = (0.46, 0.36, 0.27)         # thickness of its three sections
SLING_AT = [(x, z) for x in (-0.55, 0.55) for z in (-1.35, 1.25)]   # on the car, x right and z ahead
SLING_UP_M = 0.62


def lorry_mesh():
    """x right, up, z ahead, its middle on the ground."""
    long, wide = LORRY_M
    front, bed = long / 2, BED_M[1]
    rows = [  # x, up, z of the foot's middle; long (z), high, wide (x); colour
        (0, 0.55, 0, long - 0.3, 0.30, 0.95, DARK),
        (0, bed - 0.16, BED_M[0], 6.7, 0.14, wide, STEEL),
        (0, 0.62, front - 1.05, 2.1, 1.15, wide, CAB), (0, 1.77, front - 1.17, 1.86, 1.05, wide - 0.12, CAB), (0, 2.82, front - 1.25, 1.6, 0.12, wide - 0.3, CAB),
        (0, 1.86, front - 0.235, 0.03, 0.80, wide - 0.35, GLASS), (0, 0.42, front - 0.02, 0.12, 0.34, wide, DARK), (0, 0.92, front + 0.005, 0.03, 0.42, 1.5, DARK),
        (0, 0.85, PIVOT_M[0], 0.85, 0.75, wide - 0.3, DARK), (0, 1.6, PIVOT_M[0], 0.62, PIVOT_M[1] - 1.6, 0.62, CRANE),
        (0, bed - 0.02, BED_M[0] + 3.3, 0.10, 0.75, wide, CRANE)]
    for side in (-1, 1):
        rows += [(side * (wide / 2 - 0.09), 1.92, front - 1.15, 1.0, 0.68, 0.10, GLASS), (side * (wide / 2 + 0.0), bed - 0.17, BED_M[0], 6.7, 0.16, 0.05, CRANE),
                 (side * (wide / 2 - 0.35), 0.80, front + 0.012, 0.03, 0.20, 0.40, WHITE), (side * (wide / 2 - 0.30), 0.80, -front + 0.10, 0.05, 0.16, 0.42, RED),
                 (side * (wide / 2 + 0.25), 0.30, PIVOT_M[0], 0.22, 1.0, 0.22, CRANE), (side * (wide / 2 + 0.25), 0.02, PIVOT_M[0], 0.60, 0.10, 0.60, DARK)]
    table = np.array([row[:6] for row in rows])
    solid = boxes(table[:, :3], (0.0, 1.0), table[:, [3, 4, 5]], np.array([row[6] for row in rows]))
    return merge([solid, *(_wheel(side * (wide / 2 - 0.17), z) for side in (-1, 1) for z in (front - 1.35, -2.1, -3.4))])


def _wheel(x: float, z: float, r: float = 0.50, wide: float = 0.32, sides: int = 16):
    a = np.linspace(0, 2 * np.pi, sides + 1)
    rim = lambda px, radius: np.column_stack([np.full(sides + 1, px), r + radius * np.sin(a), z + radius * np.cos(a)])
    ring = lambda p, q: np.stack([p[:-1], q[:-1], q[1:], p[1:]], axis=1)
    side = x + np.sign(x) * wide / 2
    back = x - np.sign(x) * wide / 2
    return merge([quads(ring(rim(back, r), rim(side, r)), TYRE), quads(ring(rim(side, r), rim(side, 0.55 * r)), TYRE),
                  quads(ring(rim(side, 0.55 * r), rim(side - np.sign(x) * 0.03, 0.0)), STEEL)])


def beam_mesh(rgb):
    """A box from 0 to 1 along z, 1 wide and high about its middle."""
    below = np.array([[(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, -0.5, 1.0), (-0.5, -0.5, 1.0)]])     # boxes() leaves this side open
    return merge([boxes((0.0, -0.5, 0.5), (0.0, 1.0), (1.0, 1.0, 1.0), rgb), quads(below, rgb)])


class _Lorry:
    """What is drawn of one recovery."""

    def __init__(self, parent):
        from .scenery import of, to_entity
        self.root = Entity(parent=parent, ignore=True)
        make = lambda mesh, **more: to_entity(mesh, parent=self.root, **more)
        self.body = make(lorry_mesh())
        self.boom = [make(beam_mesh(CRANE if k < 2 else STEEL)) for k in range(3)]
        self.mast, self.block = make(beam_mesh(CRANE)), make(boxes((0, 0, 0), (0.0, 1.0), (0.34, 0.45, 0.30), CRANE))
        self.rope, self.slings = make(beam_mesh(DARK)), [make(beam_mesh(WHITE)) for _ in SLING_AT]
        long, wide = LORRY_M
        lamp = boxes(np.array([(x, 2.94, long / 2 - 1.2) for x in (-0.8, 0.8)]), (0.0, 1.0), (0.26, 0.16, 0.34), AMBER)
        self.lamps = [of(make(lamp), made_of.LAMP, strength) for strength in (4.0, 0.5)]
        ground = at(np.array([(-wide / 2, -long / 2), (wide / 2, -long / 2), (wide / 2, long / 2), (-wide / 2, long / 2)]) * 1.06, 0.06)
        shade = quads(ground[None], DARK)
        shade.colors[:] = (0.0, 0.0, 0.0, 0.55)
        self.shade = make(shade, depth_offset=4)
        self.shade.setTransparency(True)
        self.shade.setDepthWrite(False)

    def show(self, now: Scene, t: float) -> None:
        x, y, height, heading, climb = now.lorry
        for part in (self.body, self.shade, *self.lamps):
            part.setPos(x, height, y)
            part.rotation = (float(-np.degrees(np.arctan(climb))), float(90 - np.degrees(heading)), 0.0)
        lit = (t * FLASH_HZ) % 1.0 < 0.5
        for lamp, on in zip(self.lamps, (lit, not lit)):
            lamp.show() if on else lamp.hide()
        way = now.tip - now.pivot
        for k, (part, thick) in enumerate(zip(self.boom, BOOM_M)):
            _span(part, now.pivot + way * (k / 3 - 0.06 * (k > 0)), now.pivot + way * (k + 1) / 3, thick)
        foot = now.pivot * (1, 0, 1) + (0, height + PIVOT_M[1] - 0.4, 0)
        if now.pivot[1] - foot[1] > 0.8:                      # it stands among buildings
            self.mast.show()
            _span(self.mast, foot, now.pivot, 0.8)
        else:
            self.mast.hide()
        _span(self.rope, now.hook, now.tip, 0.05)
        self.block.setPos(*(now.hook - (0, 0.1, 0)))
        right, _, ahead = car_axes(*now.car[3:6])
        middle = np.array([now.car[0], now.car[2], now.car[1]])
        for part, (across, along) in zip(self.slings, SLING_AT):
            part.show() if now.holds else part.hide()
            if now.holds:
                _span(part, middle + right * across + ahead * along + (0, SLING_UP_M, 0), now.hook, 0.045)


def _span(part, a, b, thick: float) -> None:
    """Lay a beam from a to b."""
    way = np.asarray(b) - a
    flat = float(np.hypot(way[0], way[2]))
    part.setPos(*map(float, a))
    part.rotation = (float(-np.degrees(np.arctan2(way[1], flat))), float(np.degrees(np.arctan2(way[0], way[2]))), 0.0)
    part.setScale(thick, thick, max(float(np.linalg.norm(way)), 1e-3))


class _Job:
    def __init__(self, out_at: float):
        self.out_at, self.late, self.way, self.car, self.lorry = out_at, 0.0, None, None, None


class Recovery:
    """Belongs to a Stage. `gone`: cars that have been taken away."""

    def __init__(self, view, roadside: Roadside | None):
        self.view, self.race, self.roadside = view, getattr(view.session, "race", None), roadside
        self.root = Entity(ignore=True, name="recovery")
        self.jobs: dict[int, _Job] = {}

    @property
    def gone(self) -> np.ndarray:
        made = np.zeros(self.view.sim.n_cars, dtype=bool)
        made[[c for c, job in self.jobs.items() if self._clock(job, self.race.t) >= GONE_S]] = True
        return made

    @staticmethod
    def _clock(job: _Job, now: float) -> float:
        """s in the plan of recovery_plan.py. It waits for a car that still rolls."""
        return -1.0 if job.car is None else now - job.out_at - job.late

    def after_step(self) -> None:
        race = self.race
        if race is None:
            return
        for c in [c for c in self.jobs if not race.out[c]]:      # its player drives on
            self._end(self.jobs.pop(c))
        for c in np.flatnonzero(race.out):
            job = self.jobs.setdefault(int(c), _Job(race.t))
            if job.car is None and abs(race.sim.v[c]) < STILL_MPS:
                self._begin(job, int(c))

    def _begin(self, job: _Job, c: int) -> None:
        sim, now = self.race.sim, self.race.t
        job.car, job.late = self.view.now[c, :6].copy(), late(now - job.out_at)
        if sim.held[c] or self.roadside is None:                  # in the pit lane its crew pushes it into the garage
            return
        others = [other.way.at(0.0)[:2] for other in self.jobs.values() if other.way is not None and self._clock(other, now) < GONE_S]
        job.way = self.roadside.way_to(float(sim.s[c]), float(sim.lateral[c]), others)

    def _end(self, job: _Job) -> None:
        if job.lorry:
            for entity in reversed(job.lorry.root.children):
                destroy(entity)
            destroy(job.lorry.root)
            job.lorry = None

    def draw(self, pose: np.ndarray, blend: float) -> np.ndarray:
        """After the cars were placed: moves those at a crane and hides those that are gone. Returns where the cars are now, for
        their shadows; what throws none lies below NOWHERE."""
        if not self.jobs:
            return pose
        pose, now = pose.copy(), self.race.t - (1 - blend) * self.view.sim.dt
        for c, job in self.jobs.items():
            if job.car is None:
                continue
            t = self._clock(job, now)
            scene = moment(t, job.car, job.way) if job.way else None
            if scene is None:
                self._end(job)
                if t >= (GONE_S if job.way else CLEARED_AFTER_S - job.late):
                    self.view.cars[c].hide()
                    pose[c, 2] = NOWHERE * 2
                continue
            job.lorry = job.lorry or _Lorry(self.root)
            job.lorry.show(scene, t)
            if scene.car[2] > job.car[2] + 0.02 or not np.allclose(scene.car[:2], job.car[:2]):
                self.view.cars[c].pose(*scene.car, 0.0)
                pose[c, :6] = scene.car
                pose[c, 2] = NOWHERE * 2
        return pose
