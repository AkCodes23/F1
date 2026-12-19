"""Drive the car yourself (f1sim-drive), watch trained drivers (f1sim-watch), or watch a run while it
is still training (f1sim-live)."""
from __future__ import annotations

import argparse
import atexit
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from panda3d.core import ClockObject
from ursina import Entity, application, camera, destroy, held_keys, invoke, mouse, scene, time, window

from f1sim.car.condition_params import COMPOUNDS
from f1sim.car.params import CARS
from f1sim.sim.expert import ExpertDriver
from f1sim.track.road import circuits

from . import cameras, slipstream
from .cars import CarModel, car_tints
from .curves import ROOM, LearningCurves
from .driving import gamepad_axes, keys_held
from .godot_stream import Broadcast, UdpSender
from .guides import Guides
from .hud import Hud
from .scenery import draw_track, open_window, save_png
from .session import HumanSession, LiveSession, Playback, WatchSession, active_runs, pick_checkpoints, same_car
from .terrain import drawn_height
from .timing import SLIPSTREAM_FROM, next_car

PAGE_KEYS = "1234567890"
LIVE_FRAMES_PER_S = 30    # the live window leaves the computer to the training
FRAME_BUDGET_S = 0.04     # most time spent simulating per drawn frame, so fast playback stays smooth
JUMP_M = 20.0  # a car that moved further in one step was put somewhere else


class RaceView(Entity):
    """Steps a session at its fixed rate and draws the cars smoothly in between."""

    VIEWS = cameras.VIEWS

    def __init__(self, session, prefix: str, help_text: str = ""):  # H lists the keys now
        super().__init__()
        self.session, self.prefix = session, prefix
        self.player = 0 if isinstance(session, HumanSession) else getattr(session, "player", None)
        self.tints = car_tints(session.sim.n_cars, teams=hasattr(session, "race"))
        self.followed = self.player if self.player is not None else session.sim.n_cars - 1 if isinstance(session, WatchSession) else 0
        self.play = Playback(session.sim.dt)
        self.view = cameras.CHASE
        self.parts: list[Entity] = []
        self.page = ""  # of the telemetry, kept when the circuit changes
        self.broadcast: Broadcast | None = None  # set to send every step to Godot or a replay file
        self._pointer = None
        self._build()
        self.guides.enabled = False

    @property
    def pit_wall(self):
        return self.hud.wall

    @property
    def menu(self):
        return self.hud.menu

    def change_track(self, name: str) -> None:
        """Rebuild everything that belongs to one circuit. Drivers, speed and learning curves carry on."""
        self.session.change_track(name)
        self._rebuild()

    def _rebuild(self) -> None:
        guides, wall, self.page = self.guides.enabled, self.pit_wall.visible, self.pit_wall.page.title
        self._clear()
        self._build()
        self.guides.enabled, self.pit_wall.visible = guides, wall

    def show_runs(self, runs: list[Path]) -> None:
        """Live window only: other training runs take the place of these cars."""
        self.session.show(runs)
        self.tints, self.followed = car_tints(self.session.sim.n_cars, teams=False), 0
        self._rebuild()

    def move_to(self, name: str) -> None:
        """Change circuit after showing that it is loading, which takes a few seconds."""
        self.menu.visible = False
        self.hud.loading.show(f"Loading {circuits(self.sim.car)[name].title}")
        invoke(self.change_track, name, delay=0.05)

    def _clear(self) -> None:
        self.hud.remove()
        inside = [e for e in scene.entities if any(e is p or e.has_ancestor(p) for p in self.parts)]
        for entity in reversed(inside):  # children first: the library does not remove them with their parent
            destroy(entity)

    def _build(self) -> None:
        present = set(scene.entities)
        self._build_circuit()
        made = [e for e in scene.entities if e not in present]
        self.parts = [e for e in made if e.parent not in made]  # the rest goes with its parent

    def _build_circuit(self) -> None:
        session, self.sim = self.session, self.session.sim
        known = circuits(self.sim.car)
        road = self.sim.roads[0]
        track = self.track = road.track
        self.height, _ = drawn_height(road)
        self.slope, self.tilt = np.gradient(self.height, track.length / len(track.s)), np.tan(road.bank)
        draw_track(road)
        self.cars = [CarModel(tint, self.sim.car) for tint in self.tints]
        self.has_wakes = any(ch.name == "tow" and ch.modelled for ch in session.telemetry.channels)
        self.wakes = slipstream.Wakes(self.cars)
        self.spots = cameras.Spots(track, self.height)
        self.yaw = None
        self.before = self.now = self._snapshot()
        self.guides = Guides(session.telemetry, road, self.height, self.sim.car, getattr(session, "racing_line", None))
        self.guides.refresh(self.followed, force=True)
        self.hud = Hud(self, self.prefix + known[self.sim.names[0]].title, {n: c.title for n, c in known.items()},
                       self.page, ROOM if isinstance(session, LiveSession) else 0.0)
        self.pit_wall.visible = False
        camera.parent = self.parent
        self.draw(1.0, 1.0)

    def _snapshot(self):
        """x, y, height, heading, climb, lean (both as rise per metre) and steering angle of every car."""
        s = self.sim
        height, slope, tilt = (np.interp(s.s, self.track.s, a, period=self.track.length)
                               for a in (self.height, self.slope, self.tilt))
        angle = s.heading - np.interp(s.s, self.track.s, np.unwrap(np.arctan2(*self.track.tangent.T[::-1])))
        climb, lean = slope * np.cos(angle) + tilt * np.sin(angle), tilt * np.cos(angle) - slope * np.sin(angle)
        return np.column_stack([s.x, s.y, height + s.lateral * tilt, s.heading, climb, lean, s.steer])

    def update(self) -> None:
        self._follow_pointer()
        self.advance(time.dt)

    def advance(self, dt: float) -> None:
        if self.menu.visible:  # paused while choosing
            self.hud.advance(dt)
            return
        steps, done, until = self.play.due(dt), 0, perf_counter() + FRAME_BUDGET_S
        while done < steps and (done == 0 or perf_counter() < until):
            self.before = self.now
            self._step()
            self.now = self._snapshot()
            if self.broadcast:
                self.broadcast.after_step(self.play.rate)
            done += 1
        if done:
            self.hud.refresh()
            self.guides.refresh(self.followed)
        self.play.done(done, dt)
        self.hud.advance(dt)
        self.draw(self.play.blend, dt * max(self.play.rate, 1))

    def _step(self) -> None:
        if self.player is None:
            self.session.step()
            return
        keys = keys_held(held_keys)
        if isinstance(self.session, HumanSession):
            self.session.step(keys)
        else:
            self.session.step(keys, gamepad_axes(held_keys))

    def draw(self, blend: float, dt: float) -> None:
        moved = np.hypot(*(self.now[:, :2] - self.before[:, :2]).T)
        start = np.where((moved < JUMP_M)[:, None], self.before, self.now)  # do not glide across a reset
        pose = start + blend * (self.now - start)
        condition = self.sim.condition
        compounds = [-1] * len(self.cars) if condition is None else condition.state.compound
        for model, values, compound in zip(self.cars, pose, compounds):
            model.fit(int(compound))
            model.pose(*values)
        self._point_camera(pose, moved[self.followed] >= JUMP_M, dt)
        if self.has_wakes:
            self._draw_wakes(pose, dt)

    def _point_camera(self, pose, jumped: bool, dt: float) -> None:
        own = pose[self.followed, :6]
        if self.yaw is None or jumped:
            self.yaw = own[3]
        self.yaw += (own[3] - self.yaw) * min(1.0, cameras.CHASE_TURN_RATE * dt)
        if self.view == cameras.ONBOARD:
            shot = cameras.onboard(own)
        elif self.view == cameras.CHASE:
            shot = cameras.chase(own, self.yaw)
        else:
            shot = cameras.trackside(own, self.spots.nearest(self.sim.s[self.followed]))
        self.shot = shot
        camera.world_position, camera.rotation = shot.position, shot.rotation
        if camera.fov != shot.fov:
            camera.fov = shot.fov
        if camera.clip_plane_near != shot.near:
            camera.clip_plane_near = shot.near

    def _draw_wakes(self, pose, dt: float) -> None:
        sim, car = self.sim, self.followed
        tow = self.session.telemetry.latest(car).get("tow", 0.0)
        used = slipstream.car_ahead(sim.s, car, self.track.length, ~sim.off) if tow > SLIPSTREAM_FROM else None
        away = np.hypot(pose[:, 0] - self.shot.position[0], pose[:, 1] - self.shot.position[2])
        self.wakes.show(slipstream.opacity(sim.v, away, used, car if self.view == cameras.ONBOARD else None), dt)

    def follow(self, car: int) -> None:
        self.followed, self.yaw = car, None
        self.hud.refresh(force=True)
        self.guides.refresh(car, force=True)

    def look_from(self, car: int) -> None:
        """Follow a car and see what its driver sees."""
        self.set_view(cameras.ONBOARD)
        self.follow(car)

    def set_view(self, name: str) -> None:
        if name not in self.VIEWS:
            raise ValueError(f"no view {name!r}; there are {', '.join(self.VIEWS)}")
        self.view = name

    def toggle_menu(self) -> None:
        self.hud.help.visible = False
        self.menu.visible = not self.menu.visible

    def toggle_help(self) -> None:
        self.menu.visible = False
        self.hud.help.visible = not self.hud.help.visible

    def toggle_telemetry(self) -> None:
        self.pit_wall.visible = not self.pit_wall.visible
        self.pit_wall.refresh(self.followed, force=True)

    def _neighbour(self, step: int) -> str:
        names = list(circuits(self.sim.car))
        return names[(names.index(self.sim.names[0]) + step) % len(names)]

    def _follow_pointer(self) -> None:
        pointer = (mouse.x, mouse.y)
        if pointer != self._pointer:
            self._pointer = pointer
            self.hud.point(*pointer)

    def click(self, across: float, up: float) -> None:
        """Coordinates are ursina's: heights of the window from its middle."""
        if self.hud.click(across, up) or self.menu.visible:
            return
        if self.hud.help.visible:
            self.hud.help.visible = False
            return
        places = np.column_stack([self.now[:, 0], self.now[:, 2] + 0.5, self.now[:, 1]])
        car = cameras.picked(*self._others_on_screen(places, (across, up)))
        if car is not None:
            self.look_from(car)

    def _others_on_screen(self, places, click):
        points, zoom = cameras.on_screen(places, self.shot, window.aspect_ratio)
        if self.view == cameras.ONBOARD:
            points[self.followed, 2] = -1.0  # you sit in this one
        return points, click, zoom

    def input(self, key: str) -> None:
        actions = {"left mouse down": lambda: self.click(mouse.x, mouse.y), "m": self.toggle_menu, "h": self.toggle_help,
                   "t": self.toggle_telemetry, "escape": self._escape, "r": self._restart,
                   ",": lambda: self.move_to(self._neighbour(-1)), ".": lambda: self.move_to(self._neighbour(1)),
                   "-": self.play.slower, "+": self.play.faster, "=": self.play.faster,
                   "c": lambda: self.set_view(self.VIEWS[(self.VIEWS.index(self.view) + 1) % len(self.VIEWS)]),
                   "tab": lambda: self.follow(next_car(self.hud.rows, self.followed)), "l": self._toggle_guides,
                   "p": lambda: self._turn_page(None), "b": self._box}
        if key in actions:
            actions[key]()
        elif key in PAGE_KEYS:
            self._turn_page(PAGE_KEYS.index(key))

    def _turn_page(self, at: int | None) -> None:
        self.pit_wall.next_page() if at is None else self.pit_wall.turn_to(at)
        self.pit_wall.visible = True
        self.pit_wall.refresh(self.followed, force=True)

    def _toggle_guides(self) -> None:
        self.guides.enabled = not self.guides.enabled
        self.guides.refresh(self.followed, force=True)

    def _box(self) -> None:
        if self.player is not None and hasattr(self.session, "pit_request"):
            self.session.pit_request()

    def _escape(self) -> None:
        if self.menu.visible or self.hud.help.visible:
            self.menu.visible = self.hud.help.visible = False
        else:
            application.quit()

    def _restart(self) -> None:
        self.session.restart()
        if self.session.sim is not self.sim:  # a race starts a new simulation
            self._rebuild()
        self.before = self.now = self._snapshot()
        self.yaw = None


def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--track", default="Spielberg", metavar="TRACK",
                        help=f"{', '.join(circuits(CARS['f1-2025']))}")
    parser.add_argument("--car", default="f1", choices=list(CARS))
    parser.add_argument("--screenshot", type=Path, help="simulate --after seconds off-screen, save a PNG and exit")
    parser.add_argument("--after", type=float, default=10.0)
    parser.add_argument("--view", choices=cameras.VIEWS, default=cameras.CHASE, help="where the camera is at the start")
    parser.add_argument("--log", type=Path, metavar="FOLDER", help="write every telemetry sample to CSV files here")
    parser.add_argument("--godot", action="store_true", help="also show the cars in the Godot viewer (see godot/README.md)")
    parser.add_argument("--record", type=Path, metavar="FILE", help="also write a replay, such as out/race.f1replay")
    return parser


def _check_track(parser, args) -> None:
    known = circuits(CARS[args.car])
    if args.track not in known:
        parser.error(f"the {args.car} car has no circuit {args.track!r}; choose from {', '.join(known)}")


def _title(args) -> str:
    return circuits(CARS[args.car])[args.track].title


def _run(args, session, prefix, help_text) -> None:
    title = prefix + _title(args)
    atexit.register(lambda: session.telemetry.close())  # whichever circuit is open by then
    app = open_window(title, offscreen=bool(args.screenshot))
    view = RaceView(session, prefix, help_text)
    view.set_view(args.view)
    if args.godot or args.record:
        view.broadcast = Broadcast(session, UdpSender() if args.godot else None, args.record,
                                   Path("godot/circuits") if args.godot else None)
        atexit.register(view.broadcast.close)
    if isinstance(session, LiveSession):
        if not args.screenshot:
            ClockObject.getGlobalClock().setMode(ClockObject.MLimited)
            ClockObject.getGlobalClock().setFrameRate(LIVE_FRAMES_PER_S)
        LearningCurves(session, view, None if args.runs else Path("runs"))
    if not args.screenshot:
        app.run()
        return
    view.ignore = True  # time is advanced by hand below
    for _ in range(int(args.after / session.sim.dt)):
        view.advance(session.sim.dt)
    for _ in range(3):
        app.step()
    save_png(app, args.screenshot)


def drive() -> None:
    parser = _parser("Drive a circuit yourself.")
    parser.add_argument("--rival", type=Path, help="who to race: expert, or a trained model such as runs/one_circuit_ppo/best.zip")
    parser.add_argument("--fuel", type=float, default=30.0, metavar="KG", help="fuel at the start (f1-2025 car)")
    parser.add_argument("--tyres", default="medium", choices=list(COMPOUNDS), help="f1-2025 car only")
    args = parser.parse_args()
    rivals = []
    if args.rival and str(args.rival) == "expert":
        rivals = [("Expert", ExpertDriver)]
    elif args.rival:
        args.car = json.loads((args.rival.parent / "config.json").read_text())["car"]  # it only knows its own car
        from f1sim.rl.evaluate import load_policy
        rivals = [("AI", load_policy(args.rival))]
    setup = {"fuel": args.fuel, "compound": args.tyres} if CARS[args.car].dynamic else None
    _check_track(parser, args)
    _run(args, HumanSession(args.track, args.car, rivals, args.log, setup), "",
         "W/S or Up/Down: throttle, brake    A/D or Left/Right: steer    R: restart    Tab: switch car    T: telemetry    P: next page    L: racing line    Esc: quit")


def watch() -> None:
    parser = _parser("Watch one driver at several stages of its training, all on track together.")
    parser.add_argument("run", type=Path, help="a training run folder, e.g. runs/all_ppo")
    parser.add_argument("--stages", type=int, default=5)
    parser.add_argument("--expert", action="store_true", help="add the hand-built racing-line driver")
    args = parser.parse_args()
    args.car = json.loads((args.run / "config.json").read_text())["car"]  # a driver only knows its own car
    from f1sim.rl.evaluate import load_policy
    drivers = [(label, load_policy(path)) for label, path in pick_checkpoints(args.run, args.stages)]
    if args.expert:
        drivers.append(("Expert", ExpertDriver))
    _check_track(parser, args)
    _run(args, WatchSession(args.track, drivers, args.car, args.log), "",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: restart    Esc: quit")


def live() -> None:
    parser = _parser("Watch training while it runs. Each car is one run's newest checkpoint.")
    parser.add_argument("runs", nargs="*", type=Path, help="run folders; default: every run training now")
    parser.set_defaults(track=None)
    args = parser.parse_args()
    import torch
    from f1sim.rl.evaluate import load_policy
    torch.set_num_threads(1)  # leave the processor to the training
    runs = args.runs or active_runs(Path("runs"))
    args.track = args.track or json.loads((runs[0] / "config.json").read_text())["tracks"][0]
    same, args.car = same_car(runs)
    if len(same) < len(runs):
        print(f"showing only the runs that drive the {args.car} car: {', '.join(r.name for r in same)}")
    runs = same
    _check_track(parser, args)
    _run(args, LiveSession(args.track, runs, load_policy, args.car, args.log), "Training live: ",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: restart    Esc: quit (training carries on)")
