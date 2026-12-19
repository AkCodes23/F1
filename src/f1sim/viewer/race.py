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
from ursina import Entity, Mesh, Text, Vec3, application, camera, color, destroy, held_keys, invoke, scene, time, window

from f1sim.car.condition_params import COMPOUNDS
from f1sim.car.params import CARS
from f1sim.sim.expert import ExpertDriver
from f1sim.track.road import circuits, reference_lap

from .car_mesh import build_car_mesh
from .controls import HELP, CircuitMenu, ControlBar
from .godot_stream import Broadcast, UdpSender
from .guides import Guides
from .pitwall import PitWall
from .scenery import draw_track, open_window, save_png, to_entity
from .terrain import drawn_height
from .session import HumanSession, LiveSession, Playback, WatchSession, active_runs, pick_checkpoints, same_car

KEYS = {"left": ("a", "left arrow"), "right": ("d", "right arrow"),
        "throttle": ("w", "up arrow"), "brake": ("s", "down arrow", "space")}
COLOURS = [(0.85, 0.10, 0.10), (0.95, 0.55, 0.05), (0.95, 0.85, 0.15), (0.10, 0.65, 0.35),
           (0.10, 0.45, 0.90), (0.60, 0.25, 0.80), (0.95, 0.50, 0.70), (0.90, 0.92, 0.95)]
CHASE_BACK_M, CHASE_UP_M, CHASE_AIM_UP_M, CHASE_FOV = 9.0, 3.0, 1.0, 75
CHASE_TURN_RATE = 6.0    # 1/s, how quickly the camera swings behind the car
LIVE_FRAMES_PER_S = 30    # the live window leaves the computer to the training
LIVE_REFRESH_S = 5.0     # how often to look for a newer checkpoint
FRAME_BUDGET_S = 0.04    # most time spent simulating per drawn frame, so fast playback stays smooth


class RaceView(Entity):
    """Steps a session at its fixed rate and draws the cars smoothly in between."""

    def __init__(self, session, prefix: str, help_text: str):
        super().__init__()
        self.session, self.prefix, self.help_text = session, prefix, help_text
        self.colours = _colours(session.sim.n_cars)
        self.followed = session.sim.n_cars - 1 if isinstance(session, WatchSession) else 0  # watch: the best
        self.play = Playback(session.sim.dt)
        self.bar = ControlBar(self.toggle_menu, self.play.slower, self.play.faster)
        self.loading = Text("", parent=camera.ui, origin=(0, 0), position=(0, 0.1, -6), scale=2, color=color.white)
        self.parts: list[Entity] = []
        self.page = ""  # of the telemetry, kept when the circuit changes
        self.broadcast: Broadcast | None = None  # set to send every step to Godot or a replay file
        self._build()

    def change_track(self, name: str) -> None:
        """Rebuild everything that belongs to one circuit. Drivers, speed and learning curves carry on."""
        self.session.change_track(name)
        self._rebuild()

    def _rebuild(self) -> None:
        guides, wall, self.page = self.guides.enabled, self.pit_wall.enabled, self.pit_wall.page.title
        self._clear()
        self._build()
        self.guides.enabled, self.pit_wall.enabled, self.speed.enabled = guides, wall, not wall

    def show_runs(self, runs: list[Path]) -> None:
        """Live window only: other training runs take the place of these cars."""
        self.session.show(runs)
        self.colours, self.followed = _colours(self.session.sim.n_cars), 0
        self._rebuild()

    def move_to(self, name: str) -> None:
        """Change circuit after showing that it is loading, which takes a few seconds."""
        self.menu.enabled = False
        self.loading.text = f"Loading {circuits(self.sim.car)[name].title}"
        invoke(self._arrive, name, delay=0.05)

    def _arrive(self, name: str) -> None:
        self.change_track(name)
        self.loading.text = ""

    def _clear(self) -> None:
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
        car = self.sim.car
        self.cars = [to_entity(build_car_mesh(tint, car.length, car.width)) for tint in self.colours]
        for entity in self.cars:
            Entity(parent=entity, model="quad", texture="radial_gradient", color=color.rgba(0, 0, 0, 0.75), rotation_x=90,
                   y=0.06, scale=(car.width * 1.7, car.length * 1.35))  # soft shadow, grounds the car on the road
        self.yaw = None
        self.before = self.now = self._snapshot()
        rows = 5 + self.sim.n_cars
        panel(window.top_left + (0.015, -0.015), 0.64, 0.06 + 0.027 * rows)
        Text(self.prefix + known[self.sim.names[0]].title, position=window.top_left + (0.03, -0.03), scale=1.4, color=color.white)
        self.timing = Text("", position=window.top_left + (0.03, -0.09), color=color.white)
        self.speed = Text("", position=window.bottom_right + (-0.30, 0.13), scale=2.5, color=color.white)
        Text(f"{self.help_text}\n{HELP}", position=window.bottom_left + (0.03, 0.065), scale=0.7, color=color.white)
        self.pit_wall = PitWall(session.telemetry, session.labels, panel, clock, self.page)
        self.speed.enabled = False  # the pit wall shows it
        self.guides = Guides(session.telemetry, road, self.height, car)
        self.guides.refresh(self.followed, force=True)
        self.menu = CircuitMenu({n: c.title for n, c in known.items()}, self.sim.names[0], self.move_to)
        camera.parent, camera.fov = self.parent, CHASE_FOV
        self.draw(1.0, 1.0)

    def _snapshot(self):
        """x, y, height, heading, climb and lean (both as rise per metre) of every car."""
        s = self.sim
        height, slope, tilt = (np.interp(s.s, self.track.s, a, period=self.track.length)
                               for a in (self.height, self.slope, self.tilt))
        angle = s.heading - np.interp(s.s, self.track.s, np.unwrap(np.arctan2(*self.track.tangent.T[::-1])))
        climb, lean = slope * np.cos(angle) + tilt * np.sin(angle), tilt * np.cos(angle) - slope * np.sin(angle)
        return np.column_stack([s.x, s.y, height + s.lateral * tilt, s.heading, climb, lean])

    def update(self) -> None:
        self.advance(time.dt)

    def advance(self, dt: float) -> None:
        if self.menu.enabled:  # paused while choosing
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
            self.pit_wall.refresh(self.followed, self.colours[self.followed])
            self.guides.refresh(self.followed)
        self.play.done(done, dt)
        self.bar.show(self.play.rate, self.play.reached)
        self.draw(self.play.blend, dt * max(self.play.rate, 1))

    def toggle_menu(self) -> None:
        self.menu.enabled = not self.menu.enabled

    def _neighbour(self, step: int) -> str:
        names = list(circuits(self.sim.car))
        return names[(names.index(self.sim.names[0]) + step) % len(names)]

    def _step(self) -> None:
        if isinstance(self.session, HumanSession):
            self.session.step({name for name, keys in KEYS.items() if any(held_keys[k] for k in keys)})
        else:
            self.session.step()

    def draw(self, blend: float, dt: float) -> None:
        moved = np.hypot(*(self.now[:, :2] - self.before[:, :2]).T)
        start = np.where((moved < 20)[:, None], self.before, self.now)  # do not glide across a reset
        pose = start + blend * (self.now - start)
        for entity, (x, y, h, heading, climb, lean) in zip(self.cars, pose):
            entity.position = (x, h, y)
            entity.rotation = (-np.degrees(np.arctan(climb)), 90 - np.degrees(heading), np.degrees(np.arctan(lean)))
        x, y, h, heading, climb, _ = pose[self.followed]
        if self.yaw is None or moved[self.followed] >= 20:
            self.yaw = heading
        self.yaw += (heading - self.yaw) * min(1.0, CHASE_TURN_RATE * dt)
        camera.world_position = (x - CHASE_BACK_M * np.cos(self.yaw), h + CHASE_UP_M - CHASE_BACK_M * climb, y - CHASE_BACK_M * np.sin(self.yaw))
        camera.rotation = (float(np.degrees(np.arctan2(CHASE_UP_M - CHASE_AIM_UP_M - CHASE_BACK_M * climb, CHASE_BACK_M))),
                           float(90 - np.degrees(self.yaw)), 0)
        self.speed.text = f"{self.sim.v[self.followed] * 3.6:.0f} km/h"
        self.timing.text = self._timing_text()

    def _timing_text(self) -> str:
        sim, session = self.sim, self.session
        pole = f"Real pole  {clock(reference_lap(sim.names[0], sim.car))}"
        if isinstance(session, HumanSession):
            started = sim.start[0] + sim.travelled[0] >= 0
            lines = [f"Lap  {clock(sim.lap_clock[0]) if started else 'starts at the line'}",
                     f"Best  {clock(session.best_lap)}", pole]
            return "\n".join(lines + [self._row(c) for c in range(1, sim.n_cars)])
        if hasattr(session, "standings"):
            return "\n".join([pole, ""] + [f"{'>' if c == self.followed else ' '} {text}" for c, text in session.standings()])
        return "\n".join([pole, ""] + [self._row(c) for c in reversed(range(sim.n_cars))])

    def _row(self, c: int) -> str:
        sim = self.sim
        marker = ">" if c == self.followed else " "
        lap = self.session.telemetry.best_lap(c)
        state = "off track" if sim.off[c] else "has not learned to move yet" if sim.v[c] < 0.5 and sim.t[c] > 2 else f"lap {sim.laps[c] + 1}, {sim.s[c] / self.track.length:.0%}"
        return f"{marker} {self.session.labels[c]}:  {state}" + (f"   {clock(lap)}" if lap else "")

    def input(self, key: str) -> None:
        if key == "escape" and self.menu.enabled or key == "m":
            self.toggle_menu()
        elif key == "escape":
            application.quit()
        elif key in (",", "."):
            self.move_to(self._neighbour(1 if key == "." else -1))
        elif key in ("-", "+", "="):
            self.play.slower() if key == "-" else self.play.faster()
        elif key == "r":
            self.session.restart()
            if self.session.sim is not self.sim:  # a race starts a new simulation
                self._rebuild()
            self.before = self.now = self._snapshot()
            self.yaw = None
        elif key == "tab":
            self.followed = (self.followed - 1) % self.sim.n_cars
            self.yaw = None
            self.pit_wall.refresh(self.followed, self.colours[self.followed], force=True)
            self.guides.refresh(self.followed, force=True)
        elif key == "l":
            self.guides.enabled = not self.guides.enabled
        elif key == "p":
            self.pit_wall.next_page()
            self.pit_wall.refresh(self.followed, self.colours[self.followed], force=True)
        elif key == "t":
            self.pit_wall.enabled = not self.pit_wall.enabled
            self.speed.enabled = not self.pit_wall.enabled


class LearningCurves(Entity):
    """Share of random starts each run still crashes, against training minutes. Refreshes itself."""

    WIDTH, HEIGHT = 0.46, 0.20

    def __init__(self, session: LiveSession, view: RaceView, follow: Path | None):
        """`follow`: folder to watch for the next round of training, which then replaces the cars shown."""
        corner = window.top_right + (-self.WIDTH - 0.05, -self.HEIGHT - 0.09)
        super().__init__(parent=camera.ui, position=(corner[0], corner[1], -1))
        self.session, self.view, self.follow, self.lines, self.due = session, view, follow, [], 0.0
        panel((corner[0] - 0.015, corner[1] + self.HEIGHT + 0.05), self.WIDTH + 0.03, self.HEIGHT + 0.065)
        Text("Crash rate during training", parent=self, position=(0, self.HEIGHT + 0.035), color=color.white)
        Text("100%", parent=self, position=(0.005, self.HEIGHT - 0.005), scale=0.7, color=color.white)
        Text("0%", parent=self, position=(0.005, 0.022), scale=0.7, color=color.white)
        self.span = Text("", parent=self, position=(self.WIDTH - 0.09, 0.022), scale=0.7, color=color.white)
        self.refresh()

    def update(self) -> None:
        self.due -= time.dt
        if self.due <= 0:
            self.refresh()

    def refresh(self) -> None:
        self.due = LIVE_REFRESH_S
        runs = self.session.new_round(self.follow) if self.follow else []
        if runs:
            print(f"new round: {', '.join(r.name for r in runs)}", flush=True)
            self.view.show_runs(runs)
        before, sim = list(self.session.labels), self.session.sim
        self.session.refresh()
        for c, label in enumerate(self.session.labels):
            if label != before[c]:
                print(f"new version: {label} (car was at {sim.travelled[c]:.0f} m, {sim.v[c] * 3.6:.0f} km/h)", flush=True)
        for line in self.lines:
            destroy(line)
        end = max([row["minutes"] for curve in self.session.curves for row in curve] + [1.0])
        self.span.text = f"{end:.0f} min"
        self.lines = [
            Entity(parent=self, color=color.rgb(*tint), model=Mesh(mode="line", thickness=3, vertices=[
                Vec3(row["minutes"] / end * self.WIDTH, (0.03 + 0.94 * row["crash_rate"]) * self.HEIGHT, 0) for row in curve]))
            for curve, tint in zip(self.session.curves, self.view.colours) if len(curve) > 1]


def _colours(count: int) -> list[tuple]:
    return [COLOURS[i % len(COLOURS)] for i in range(count)]


def panel(top_left, width: float, height: float) -> Entity:
    """Dark backing that keeps text readable over any scenery."""
    return Entity(parent=camera.ui, model="quad", color=color.rgba(0.05, 0.06, 0.08, 0.78), origin=(-0.5, 0.5),
                  position=(top_left[0], top_left[1], 1), scale=(width, height))


def clock(seconds) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "-"
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--track", default="Spielberg", metavar="TRACK",
                        help=f"{', '.join(circuits(CARS['f1-2025']))}")
    parser.add_argument("--car", default="f1", choices=list(CARS))
    parser.add_argument("--screenshot", type=Path, help="simulate --after seconds off-screen, save a PNG and exit")
    parser.add_argument("--after", type=float, default=10.0)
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
