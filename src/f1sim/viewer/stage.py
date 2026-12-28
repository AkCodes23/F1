"""All that a RaceView draws around the cars and that changes from frame to frame: shadows, the safety car, the lorries that take
cars away, smoke and sparks, television cameras, and the last pass over the picture. It reads the simulation and never writes to it.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import LVecBase4f
from ursina import application, scene

from . import cameras, quality
from .car_body import hubs
from .car_mesh import coarse_car, stretch_of
from .car_shadow import NOWHERE, CarShadows
from .car_state import CarState
from .landscape import BARRIER_M, STREET_BARRIER_M
from .lens import Lens
from .look import look_of
from .particles import Particles
from .pit_area import pit_area
from .recovery import Recovery
from .recovery_plan import Roadside
from .safety_car import SafetyCar
from .scenery import casters
from .start_lights import signal
from .sun_map import SunMap
from .themes import THEMES
from .trackside import barrier_distances
from .tv_cameras import Helicopter, Hiding, Operator, TvCameras

SHARP_AHEAD_M = 14.0        # the sharp shadows lie round a place this far beyond the followed car, as the camera sees it
HIDES = ("stands", "walls", "roofs", "trees", "pits", "landmarks")   # what a television camera cannot look through
_lens: Lens | None = None   # one for the window, whichever circuit is open


class Stage:
    def __init__(self, view, entities):
        """`entities`: of draw_track."""
        self.view, self.level = view, quality.current()
        self.look = look_of(view.track.name)
        self.state, self.safety_car = CarState(view.sim), SafetyCar(view)
        track, area = view.track, pit_area(view.track)
        low, high = track.centre.min(axis=0) - 150, track.centre.max(axis=0) + 150
        hiding = Hiding([(e.drawn.vertices, e.drawn.triangles) for e in entities if e.name in HIDES], low, high)
        away = barrier_distances(track, STREET_BARRIER_M if THEMES[track.name].street else BARRIER_M)
        self.operator = Operator(TvCameras(track, view.height, away, hiding, (lambda p: area.covers(p, 2.0)) if area else None))
        ground = next(e for e in entities if e.name == "ground").height_at
        self.recovery = Recovery(view, Roadside(track, away, ground, hiding.height, (lambda p: area.covers(p, 1.5)) if area else None))
        self.helicopter = Helicopter()
        self._reds = [e for e in entities if e.name.startswith("start light ")]
        self._entities, self._seen = entities, (None, None)
        self._shadows = self._sun = self.particles = None
        self._outfit()

    def _outfit(self) -> None:
        """What the chosen quality has."""
        global _lens
        view, level, app = self.view, self.level, application.base
        self.remove()
        scene.setShaderInput("detail", LVecBase4f(float(level.materials), 0, 0, 0))
        stretch = stretch_of(view.sim.car.length, view.sim.car.width)
        self._shadows = CarShadows(app.win, scene, len(view.cars) + 1, coarse_car(), stretch, self.look.sun_way, level.car_shadows)
        self._sun = SunMap(app.win, scene, casters(self._entities), self.look.sun_way, level.sun_shadows) if level.sun_shadows and not self.look.night else None
        self.particles = Particles(scene, self.state, hubs() * stretch, level.particles)
        if level.glow and _lens is None:
            _lens = Lens(app, level.samples)
        elif not level.glow and _lens is not None:
            _lens.remove()
            _lens = None
        if _lens:
            _lens.light(self.look.floodlit > 0)

    def choose(self, name: str) -> None:
        """Another quality at once. The number of samples and of trees changes with the next circuit."""
        self.level = quality.choose(name)
        self._outfit()

    def after_step(self) -> None:
        self.safety_car.after_step()
        self.recovery.after_step()

    def shot(self, pose, dt: float) -> cameras.Shot:
        """From a television camera or the helicopter, of the followed car."""
        view, wanted = self.view, (self.view.view, self.view.followed)
        if wanted != self._seen:
            self._seen = wanted
            self.operator.cut()
            self.helicopter.cut()
        own = pose[view.followed, :6]
        if view.view == cameras.HELICOPTER:
            return self.helicopter.film(own, dt)
        return self.operator.film(own, float(view.sim.s[view.followed]), dt)

    def dress_cars(self, dt: float) -> None:
        """Flap, brakes, lights and noses of every car."""
        state, view = self.state, self.view
        flaps, brakes, noses, lamps = state.flaps(dt), state.brakes(), state.noses(), state.lamps(dt)
        for c, model in enumerate(view.cars):
            model.live(view.sim.v[c], dt, flaps[c], noses[c], brakes[c], lamps[c])

    def draw(self, pose, blend: float, dt: float) -> None:
        """After the cars were placed and the camera was pointed."""
        self.safety_car.draw(blend, dt)
        self._light_start()
        shot, followed = self.view.shot, pose[self.view.followed]
        pose = self.recovery.draw(pose, blend)
        eye, target = np.array(shot.position), np.array([followed[0], followed[2], followed[1]])
        down, turn = np.radians(shot.rotation[:2])
        way = np.array([np.sin(turn) * np.cos(down), -np.sin(down), np.cos(turn) * np.cos(down)])
        self._throw_shadows(pose, target + way * (1, 0, 1) * SHARP_AHEAD_M)
        if self._sun:
            self._sun.show(eye if np.linalg.norm(target - eye) < 80 else target - way * 60, way)
        self.particles.draw(pose, eye, dt, 70.0 / shot.fov)

    def _light_start(self) -> None:
        now = signal(self.view.session, self.view.followed)
        for k, lamp in enumerate(self._reds):
            lit = now is not None and k < now[0]
            if lamp.visible != lit:
                lamp.visible = lit

    def _throw_shadows(self, pose, middle) -> None:
        last = np.full((1, 6), NOWHERE * 2) if self.safety_car.pose is None else self.safety_car.pose[None]
        soft = np.arange(len(pose) + 1) == len(pose)      # the map holds cars of one shape only
        self._shadows.show(scene, np.vstack([pose[:, :6], last]), middle, soft)

    def remove(self) -> None:
        """What is not an entity of the scene."""
        for part in (self._shadows, self._sun):
            if part:
                part.remove()
        if self.particles:
            self.particles.root.removeNode()
        self._shadows = self._sun = self.particles = None
