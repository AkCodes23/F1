"""Pit crews in the picture, the wheels they carry, and the replay of a stop."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import GeomNode, GeomTriangles, NodePath
from ursina import Entity, destroy

from f1sim.race.pit_crew import WHEELS  # noqa: F401  (the order of the wheels below)
from f1sim.race.stop_log import in_words

from . import style
from .cameras import FAR_NEAR_M, Shot, car_axes, car_rotation
from .car_mesh import FRONT_WIDE_M, REAR_WIDE_M, WHEEL_RADIUS_M, _moved, _wheel
from .crew_figures import bodies
from .crew_motion import STEP_S, car_lift, ease, stances, walking_in, wheels
from .pages import COMPOUND_NAMES
from .pit_area import pit_area
from .pit_clock import PitClock, of_record
from .pit_lights import PitLights
from .stop_replay import Crew, StopRecorder
from .widgets import make_geom

SEEN_FROM_M = 220.0       # further from the camera the crew is not drawn
WALK_S = 3.5              # between the garage and the places
SLOW_MOTION = 0.5
CAMERA_M = (9.5, 5.0, 4.6)  # ahead of the box, towards the lane, up
CAMERA_FOV, AIM_UP_M = 48.0, 0.5
FILMED_S = 1.6, 1.2        # before and after a stop that the camera at the box has the car


@lru_cache(maxsize=16)
def _loose_wheel(compound: int, front: bool) -> GeomNode:
    mesh = _moved(_wheel(0.0, 0.0, FRONT_WIDE_M if front else REAR_WIDE_M, style.TYRES[COMPOUND_NAMES[compound]][1]), (0, -WHEEL_RADIUS_M, 0))
    node = GeomNode("loose wheel")
    node.addGeom(make_geom(mesh.vertices, mesh.colors, mesh.triangles, GeomTriangles))
    return node


class _Team:
    """The crew of one box, drawn anew in every frame."""

    def __init__(self, place, rotation, out: int, tints):
        self.root = Entity(ignore=True, double_sided=True, shader=Entity.default_shader)
        self.root.setPos(*place)
        self.root.rotation = rotation
        self.root.setTwoSided(True)
        self.out, self.tints, self._node = out, tints, GeomNode("crew")
        self.root.attachNewNode(self._node)
        self._wheels: list[NodePath] = []
        self._fitted = None

    def show(self, crew: Crew) -> None:
        rows, walked = stances(crew.work, min(crew.t, crew.work.green - STEP_S) if crew.held else crew.t, self.out), None
        share = min((crew.t + 2.5 + WALK_S) / WALK_S, (crew.work.total + 1.0 + WALK_S - crew.t) / WALK_S)
        if share < 1:
            rows, walked = walking_in(rows, max(share, 0.0), self.out)
        self._node.removeAllGeoms()
        self._node.addGeom(make_geom(*bodies(rows, *self.tints, walked), GeomTriangles))
        self._place_wheels(crew, share)
        self.root.show()

    def _place_wheels(self, crew: Crew, share: float) -> None:
        if self._fitted != (crew.old, crew.new):
            for wheel in self._wheels:
                wheel.removeNode()
            self._fitted = crew.old, crew.new
            self._wheels = [self.root.attachNewNode("wheel") for _ in range(8)]   # wheels of a kind share their geometry
            for k, wheel in enumerate(self._wheels):
                wheel.attachNewNode(_loose_wheel(self._fitted[k // 4], k % 4 < 2))
        away = self.out * 3.2 * (1 - float(ease(share)))      # they come and go with the crew
        places = np.vstack(wheels(crew.work, crew.t)) + (away, 0, 0)
        changing = 0 <= crew.t <= crew.work.total
        for k, (wheel, at) in enumerate(zip(self._wheels, places)):
            wheel.setPos(*at)
            on_car = not changing and (crew.t < 0) == (k < 4)
            wheel.hide() if on_car else wheel.show()


class CrewView:
    """Belongs to a RaceView and its circuit. `shown`: the crews in the picture now."""

    def __init__(self, view):
        self.view, self.film = view, StopRecorder(view.session.race)
        self.shown: list[Crew] = []
        self.area = pit_area(view.track)
        self.clock = PitClock(view.session.race, view.session.control.penalties)
        self.lights = PitLights(self.area, view.sim.roads[0]) if self.area else None
        self._teams: dict[int, _Team] = {}
        self._changing: set[int] = set()
        self._clip, self._at, self._turn = None, 0.0, 0

    @property
    def replaying(self) -> bool:
        return self._clip is not None

    def after_step(self, poses) -> None:
        self.film.after_step(poses)
        self.clock.after_step()

    # ---------------------------------------------------------------- replay

    def next_replay(self) -> None:
        """The latest stop, then the one before it, and so on."""
        clips = self.film.clips
        if not clips:
            self.view.hud.say("No stop to show yet")
            return
        self._clip, self._at = (len(clips) if self._clip is None else self._clip or len(clips)) - 1, 0.0
        record = clips[self._clip].record
        name = self.view.session.labels[record.car]
        self.view.hud.tower.visible = False
        self.view.hud.banner.show("green", f"Replay {self._clip + 1} of {len(clips)}: {in_words(record, name)}")

    def stop_replay(self) -> None:
        self._clip = None
        self.view.hud.tower.visible = True
        self.view.hud.refresh(force=True)

    def advance(self, dt: float) -> None:
        """Draw the next picture of the replay."""
        clip = self.film.clips[self._clip]
        self._at += dt * SLOW_MOTION
        t = clip.times[0] + self._at
        if t >= clip.times[-1]:
            self.stop_replay()
            return
        k = int(np.searchsorted(clip.times, t, side="right")) - 1
        blend = float((t - clip.times[k]) / (clip.times[k + 1] - clip.times[k]))
        self.view.draw_cars(clip.poses[k] + blend * (clip.poses[k + 1] - clip.poses[k]), clip.compounds[k])
        self.view.point(self._shot(int(self.view.session.race.pits._box(clip.record.car))))
        self.draw(clip.crews[k], blend * (clip.times[k + 1] - clip.times[k]))
        self.view.hud.pit.show(of_record(clip.record, t))

    def shot_of(self, car: int) -> Shot | None:
        """From the camera at the box, while this car stands there, comes to it or leaves it."""
        crew = next((crew for crew in self.film.now if crew.car == car), None)
        return self._shot(crew.box) if crew and self.area and -FILMED_S[0] < crew.t < crew.work.total + FILMED_S[1] else None

    def remove(self) -> None:
        """The crews came during the race, so the circuit does not know them."""
        for team in self._teams.values():
            destroy(team.root)
        self._teams.clear()

    def _shot(self, box: int) -> Shot:
        area, (ahead, aside, up) = self.area, CAMERA_M
        ground = float(area.level(self.view.sim.roads[0], area.box[box][None])[0])
        place = area.box[box] + ahead * area.box_ahead[box] - aside * area.box_out[box]
        x, z = area.box[box] - place
        down = np.degrees(np.arctan2(up - AIM_UP_M, np.hypot(x, z)))
        return Shot((float(place[0]), ground + up, float(place[1])), (float(down), float(np.degrees(np.arctan2(x, z))), 0.0), CAMERA_FOV, FAR_NEAR_M)

    # ---------------------------------------------------------------- picture

    def draw(self, crews: list[Crew], late: float = 0.0) -> None:
        """After the cars and the camera were placed. `late`: s since the step that `crews` belong to."""
        if self.area is None:
            return
        camera = np.array(self.view.shot.position)[[0, 2]]
        away = {crew.box: float(np.hypot(*(self.area.box[crew.box] - camera))) for crew in crews}
        first = self.view.followed if self._clip is None else self.film.clips[self._clip].record.car
        # The crew of this car moves in every frame, the others take turns: the figures of one crew cost some ms
        self.shown = sorted((self._later(crew, late) for crew in crews if away[crew.box] < SEEN_FROM_M),
                            key=lambda crew: (crew.car != first, away[crew.box]))
        busy = {crew.box for crew in self.shown}
        for box, team in self._teams.items():
            if box not in busy:
                team.root.hide()
        for k, crew in enumerate(self.shown):
            new = crew.box not in self._teams
            if new:
                self._teams[crew.box] = self._make(crew.box)
            if new or k == 0 or k == 1 + self._turn % max(len(self.shown) - 1, 1) or self._teams[crew.box].root.isHidden():
                self._teams[crew.box].show(crew)
        self._turn += 1
        self.lights.show({crew.box: crew.t >= crew.work.green and not crew.held for crew in self.shown})
        self._lift_cars()

    @staticmethod
    def _later(crew: Crew, late: float) -> Crew:
        """The clock stands only while a penalty is served or the car is held, which a step's length does not show."""
        if 0 <= crew.t <= crew.work.total:
            return crew._replace(t=min(crew.t + late, crew.work.total))
        return crew._replace(t=min(crew.t + late, -1e-3) if crew.t < 0 else crew.t + late)

    def _lift_cars(self) -> None:
        cars, changing = self.view.cars, {c.car: c for c in self.shown if 0 <= c.t <= c.work.total}
        for car in self._changing - set(changing):
            cars[car].wheels.show()
        for car, crew in changing.items():
            cars[car].wheels.hide()
            cars[car].setY(cars[car].getY() + car_lift(crew.work, crew.t))
        self._changing = set(changing)

    def _make(self, box: int) -> _Team:
        area, road = self.area, self.view.sim.roads[0]
        x, y = area.box[box]
        heading = float(np.arctan2(area.box_ahead[box][1], area.box_ahead[box][0]))
        right = car_axes(heading, 0.0, 0.0)[0]
        out = 1 if right[[0, 2]] @ area.box_out[box] > 0 else -1
        ground = float(area.level(road, area.box[box][None])[0])
        return _Team((x, ground, y), car_rotation(heading, 0.0, 0.0), out, self.view.tints[box % len(self.view.tints)])
