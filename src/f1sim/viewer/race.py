"""Drive the car yourself (f1sim-drive), watch trained drivers (f1sim-watch), or watch a run while it
is still training (f1sim-live)."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ursina import Entity, application, camera, destroy, held_keys, invoke, mouse, scene, time, window

from f1sim.car.condition_params import COMPOUNDS
from f1sim.car.params import CARS
from f1sim.sim.expert import ExpertDriver
from f1sim.track.road import circuits

from . import cameras, driving_help, quality, slipstream
from .cars import car_models, car_tints
from .crew_view import CrewView
from .curves import ROOM
from .driving import gamepad_axes, keys_held
from .guides import Guides
from .hud import Hud
from .keys import press
from .launch import check_track, parser as _options, run
from .rain import RainView
from .replay import ReplayWriter
from .scenery import draw_track, open_window  # noqa: F401  (the second one for tests)
from .session import HumanSession, LiveSession, Playback, WatchSession, active_runs, pick_checkpoints, same_car
from .settings import load_settings, save_settings
from .sound import Sound, loudspeakers
from .stage import Stage
from .terrain import drawn_height
from .timing import next_car

BATTERY_WORDS = {"race": "Battery: lasts the race", "deploy": "Battery: full power now", "harvest": "Battery: only recharging"}
FRAME_BUDGET_S = 0.04     # most time spent simulating per drawn frame, so fast playback stays smooth
SURE_S = 3.0              # within which a key that ends a race has to be pressed again
JUMP_M = 20.0  # a car that moved further in one step was put somewhere else


class RaceView(Entity):
    """Steps a session at its fixed rate and draws the cars smoothly in between."""

    VIEWS = cameras.VIEWS

    def __init__(self, session, prefix: str, help_text: str = ""):  # H lists the keys now
        super().__init__()
        self.session, self.prefix = session, prefix
        self.tints = car_tints(session.sim.n_cars, teams=self.in_teams)
        self.followed = self.player if self.player is not None else session.sim.n_cars - 1 if isinstance(session, WatchSession) else 0
        self.play = Playback(session.sim.dt)
        self.view = cameras.CHASE
        self.parts: list[Entity] = []
        self.page = ""  # of the telemetry, kept when the circuit changes
        self.recorder: ReplayWriter | None = None  # set to record every step to a replay file
        self._pointer = None
        self.paused, self._asked = False, ("", -np.inf)
        if hasattr(session, "next_help"):
            settings = load_settings()
            saved = settings.get("driving_help")
            session.help_level = saved if saved in driving_help.LEVELS else session.help_level
            session.sensitivity = driving_help.sensitivity_from(settings.get("steering_sensitivity"))
        self.sound = Sound(loudspeakers())
        self._build()
        self.guides.enabled = False

    @property
    def in_teams(self) -> bool:
        """Races are between teams, other sessions between drivers."""
        return hasattr(self.session, "race")

    @property
    def player(self) -> int | None:
        """The car that the person drives."""
        return 0 if isinstance(self.session, HumanSession) else getattr(self.session, "player", None)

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
        self.stage.remove()
        if self.crews:
            self.crews.remove()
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
        surroundings = draw_track(road, self.sim.n_cars if self.in_teams else None, getattr(session, "racing_line", None))
        self.cars = car_models(self.tints, self.sim.car, self.in_teams)
        self.has_wakes = any(ch.name == "tow" and ch.modelled for ch in session.telemetry.channels)
        self.wakes, self.rain = slipstream.Wakes(self.cars), RainView(self)
        self.stage = Stage(self, surroundings)
        self.yaw = None
        self.crews = CrewView(self) if getattr(session, "race", None) is not None else None
        self.before = self.now = self._snapshot()
        self.guides = Guides(session.telemetry, road, self.height, self.sim.car, getattr(session, "racing_line", None))
        self.guides.refresh(self.followed, force=True)
        self.hud = Hud(self, getattr(session, "title", self.prefix) + known[self.sim.names[0]].title, {n: c.title for n, c in known.items()},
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
        self.sound.advance(self, time.dt, moving=not self.menu.visible and not self.paused and not (self.crews and self.crews.replaying))

    def advance(self, dt: float) -> None:
        if self.menu.visible or self.paused:  # paused while choosing too
            self.hud.advance(dt)
            return
        if self.crews and self.crews.replaying:  # and while a stop is shown again
            self.crews.advance(dt)
            self.hud.advance(dt)
            return
        steps, done, until = self.play.due(dt), 0, perf_counter() + FRAME_BUDGET_S
        while done < steps and (done == 0 or perf_counter() < until):
            self.before = self.now
            self._step()
            if self.session.sim is not self.sim:  # the next round of a season
                self._rebuild()
            self.now = self._snapshot()
            self.stage.after_step()
            if self.crews:
                self.crews.after_step(self.now)
            if self.recorder:
                self.recorder.after_step(self.play.rate)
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
        self.draw_cars(pose, [-1] * len(self.cars) if condition is None else condition.state.compound)
        self.stage.dress_cars(dt)
        self._point_camera(pose, moved[self.followed] >= JUMP_M, dt)
        self.stage.draw(pose, blend, dt)
        if self.crews:
            self.crews.draw(self.crews.film.now, blend * self.sim.dt)
        if self.has_wakes:
            slipstream.draw_wakes(self, pose, dt)
        self.rain.draw(pose, dt)

    def draw_cars(self, pose, compounds) -> None:
        for model, values, compound in zip(self.cars, pose, compounds):
            model.fit(int(compound))
            model.pose(*values)
            model.show()              # stage.py hides those that were taken away

    def _point_camera(self, pose, jumped: bool, dt: float) -> None:
        own = pose[self.followed, :6]
        if self.yaw is None or jumped:
            self.yaw = own[3]
        self.yaw += (own[3] - self.yaw) * min(1.0, cameras.CHASE_TURN_RATE * dt)
        if self.view == cameras.ONBOARD:
            shot = cameras.for_window(cameras.onboard(own), window.aspect_ratio)
        elif self.view == cameras.CHASE:
            shot = cameras.for_window(cameras.chase(own, self.yaw), window.aspect_ratio)
        else:
            shot = self.stage.shot(pose, dt)
            if self.view == cameras.TRACKSIDE and self.crews:
                shot = self.crews.shot_of(self.followed) or shot
        self.point(shot)

    def point(self, shot: cameras.Shot) -> None:
        self.shot = shot
        camera.world_position, camera.rotation = shot.position, shot.rotation
        if camera.fov != shot.fov:
            camera.fov = shot.fov
        if camera.clip_plane_near != shot.near:
            camera.clip_plane_near = shot.near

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

    def _toggle(self, panel) -> None:
        """Open or close one of the large panels, of which only one is open."""
        for other in self.hud.sheets:
            other.visible = other is panel and not panel.visible

    def toggle_menu(self) -> None:
        self._toggle(self.menu)

    def toggle_help(self) -> None:
        self._toggle(self.hud.help)

    def toggle_season(self) -> None:
        self._toggle(self.hud.season)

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
        if self.hud.close_sheets():
            return
        places = np.column_stack([self.now[:, 0], self.now[:, 2] + 0.5, self.now[:, 1]])
        car = cameras.picked(*self._others_on_screen(places, (across, up)))
        if car is not None:
            self.look_from(car)

    def _others_on_screen(self, places, click):
        points, zoom = cameras.on_screen(places, self.shot, window.aspect_ratio)
        if self.view == cameras.ONBOARD:
            points[self.followed, 2] = -1.0  # you sit in this one
        points[self.stage.recovery.gone, 2] = -1.0
        return points, click, zoom

    def input(self, key: str) -> None:
        press(self, key)

    def set_sound(self, way: int) -> None:
        """Louder, softer, or with 0 off and on again."""
        self.sound.turn(way) if way else self.sound.toggle()
        self.hud.say(self.sound.text)

    def toggle_map(self) -> None:
        self.hud.map.wanted = not self.hud.map.wanted

    def click_pointer(self) -> None:
        self.click(mouse.x, mouse.y)

    def follow_next(self) -> None:
        self.follow(next_car(self.hud.rows, self.followed))

    def next_view(self) -> None:
        views = cameras.DRIVING_VIEWS if self.at_the_wheel else self.VIEWS
        self.set_view(views[(views.index(self.view) + 1) % len(views)] if self.view in views else views[-1])

    def move_by(self, step: int) -> None:
        self.move_to(self._neighbour(step))

    def turn_page(self, at: int | None) -> None:
        self.pit_wall.next_page() if at is None else self.pit_wall.turn_to(at)
        self.pit_wall.visible = True
        self.pit_wall.refresh(self.followed, force=True)

    def toggle_guides(self) -> None:
        self.guides.enabled = not self.guides.enabled
        self.guides.refresh(self.followed, force=True)

    def box(self) -> None:
        self.session.pit_request()

    def take_wheel(self) -> None:
        """Drive the car on screen in place of its driver, at real speed, or give it back when it is yours."""
        if not hasattr(self.session, "take_over"):
            return
        if self.followed == self.player:
            self.session.hand_back()
        elif not self.session.take_over(self.followed):
            self.hud.say("This car is no longer in the race")
            return
        else:
            self.play.real_time()
            if self.view not in cameras.DRIVING_VIEWS:
                self.set_view(cameras.CHASE)
        self.hud.change_driver()

    @property
    def at_the_wheel(self) -> bool:
        return bool(getattr(self.session, "at_the_wheel", False))

    def _sure(self, what: str) -> bool:
        """Whether to do `what` now: while somebody drives, only when asked again within SURE_S."""
        (before, at), now = self._asked, perf_counter()
        if not self.at_the_wheel or (before == what and now - at < SURE_S):
            self._asked = ("", -np.inf)
            return True
        self._asked = (what, now)
        self.hud.say(f"Press the key again to {what}")
        return False

    def ask_restart(self) -> None:
        if self._sure("start the race again"):
            self.restart()

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def next_help(self) -> None:
        level = self.session.next_help()
        save_settings(driving_help=level)
        self.hud.say(driving_help.SAYS[level])

    def change_sensitivity(self, by: int) -> None:
        chosen, most = self.session.change_sensitivity(by), len(driving_help.SENSITIVITY)
        save_settings(steering_sensitivity=chosen)
        end = ", the calmest" if chosen == 1 else ", the sharpest" if chosen == most else ", the usual one" if chosen == driving_help.USUAL else ""
        self.hud.say(f"Steering sensitivity: {chosen} of {most}{end}")

    def replay_stop(self) -> None:
        if self.crews:
            self.crews.next_replay()

    def next_quality(self) -> None:
        name = quality.after(self.stage.level.name)
        self.stage.choose(name)
        self.hud.say(f"Picture quality: {name}")

    def next_battery_mode(self) -> None:
        mode = self.session.next_battery_mode() if hasattr(self.session, "next_battery_mode") else None
        if mode:
            self.hud.say(BATTERY_WORDS[mode])

    def escape(self) -> None:
        if self.hud.close_sheets():
            return
        if self.crews and self.crews.replaying:
            self.crews.stop_replay()
        elif self._sure("quit"):
            application.quit()

    def restart(self) -> None:
        self.paused = False
        self.session.restart()
        if self.session.sim is not self.sim:  # a race starts a new simulation
            self._rebuild()
        self.before = self.now = self._snapshot()
        self.yaw = None


def drive() -> None:
    parser = _options("Drive a circuit yourself.")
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
    check_track(parser, args)
    run(args, HumanSession(args.track, args.car, rivals, args.log, setup), "",
         "W/S or Up/Down: throttle, brake    A/D or Left/Right: steer    R: restart    Tab: switch car    T: telemetry    P: next page    L: racing line    Esc: quit")


def watch() -> None:
    parser = _options("Watch one driver at several stages of its training, all on track together.")
    parser.add_argument("run", type=Path, help="a training run folder, e.g. runs/all_ppo")
    parser.add_argument("--stages", type=int, default=5)
    parser.add_argument("--expert", action="store_true", help="add the hand-built racing-line driver")
    args = parser.parse_args()
    args.car = json.loads((args.run / "config.json").read_text())["car"]  # a driver only knows its own car
    from f1sim.rl.evaluate import load_policy
    drivers = [(label, load_policy(path)) for label, path in pick_checkpoints(args.run, args.stages)]
    if args.expert:
        drivers.append(("Expert", ExpertDriver))
    check_track(parser, args)
    run(args, WatchSession(args.track, drivers, args.car, args.log), "",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: restart    Esc: quit")


def live() -> None:
    parser = _options("Watch training while it runs. Each car is one run's newest checkpoint.")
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
    check_track(parser, args)
    run(args, LiveSession(args.track, runs, load_policy, args.car, args.log), "Training live: ",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: restart    Esc: quit (training carries on)")
