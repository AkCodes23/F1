"""What the programs that open a race window share: their options, and opening it."""
from __future__ import annotations

import argparse
import atexit
from pathlib import Path

from panda3d.core import ClockObject

from f1sim.car.params import CARS
from f1sim.track.road import circuits

from . import cameras
from .curves import LearningCurves
from .godot_stream import Broadcast, UdpSender
from .scenery import open_window, save_png
from .session import LiveSession

LIVE_FRAMES_PER_S = 30    # the live window leaves the computer to the training


def parser(description: str) -> argparse.ArgumentParser:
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


def check_track(parser, args) -> None:
    known = circuits(CARS[args.car])
    if args.track not in known:
        parser.error(f"the {args.car} car has no circuit {args.track!r}; choose from {', '.join(known)}")


def title_of(args) -> str:
    return circuits(CARS[args.car])[args.track].title


def run(args, session, prefix, help_text) -> None:
    from .race import RaceView  # it imports this module

    title = prefix + title_of(args)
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
