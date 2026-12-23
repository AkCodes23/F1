"""Pictures and film of the race window for the README, taken off-screen: docs/images.

    python tools/readme_pictures.py                     # every still
    python tools/readme_pictures.py race-pit-stop       # one of them
    python tools/readme_pictures.py --film out/film     # the frames of the film, for ffmpeg

Races are the same for the same seed, so a new version gives the same scenes with its own cars and looks. Slow without a
graphics card: about 2 s a frame. Different names may run side by side.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from f1sim.race.field import Entrant
from f1sim.race.sessions import new_entries
from f1sim.sim.weather import Weather
from f1sim.viewer import cameras, quality, scenery
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.race import RaceView, open_window

IMAGES = Path(__file__).parents[1] / "docs" / "images"
FPS, SETTLE_S = 30, 2.0
AIM_UP_M = 0.6             # height on the car at which such a camera looks


class Scene(NamedTuple):
    track: str
    seed: int
    at: float             # s of the race; the lights go out at 0
    car: int              # place on the grid, from 0
    view: str
    panels: bool = False
    page: str = ""        # key of a telemetry page
    seconds: float = 0.0  # of film
    place: tuple[float, ...] = ()   # of a camera of its own, m from the car: ahead, right, up; then degrees across, and
                                    # what it looks at: ahead and right of the car
    wet: bool = False
    keys: str = ""        # pressed before the picture: i for the steering wheel

RAIN = Weather(rain=6.0, water=0.8)

STILLS = {
    "race-pit-stop": Scene("Spielberg", 4, 163.6, 2, "chase", place=(7.5, -5, 2.6, 58, 0, 1)),
    "race-start-lights": Scene("Monza", 1, -0.8, 2, "chase", True),
    "race-night": Scene("Singapore", 1, 22.4, 10, "chase", True, keys="i"),
    "race-onboard": Scene("Singapore", 1, 34.0, 10, "onboard", True),
    "telemetry-overview": Scene("Monza", 1, 45.4, 11, "onboard", True, "1"),
    "telemetry-engine": Scene("Suzuka", 1, 122.4, 6, "chase", True, "6", keys="i"),
    "telemetry-aero": Scene("Sakhir", 1, 55.4, 3, "trackside", True, "7"),
    "telemetry-tyres": Scene("Spa", 1, 150.4, 1, "chase", True, "2"),
}
FILM = {
    "1": Scene("Spielberg", 4, -1.0, 4, "trackside", seconds=5.0),
    "2": Scene("Spielberg", 4, 21.0, 14, "trackside", seconds=4.0),
    "3": Scene("Sakhir", 1, 9.0, 5, "trackside", seconds=4.0),
    "4": Scene("Singapore", 1, 11.0, 15, "chase", seconds=3.5),
    "5": Scene("Spielberg", 4, 24.0, 13, "onboard", True, seconds=3.5),
}


def open_scene(scene: Scene, title: str = "") -> RaceView:
    session = RaceSession(scene.track, laps=9, seed=scene.seed, aggressive=True, weather=RAIN if scene.wet else None,
                          field=[Entrant(entry.name) for entry in new_entries(16)])
    view = RaceView(session, title, "")
    view.ignore = True                              # time passes only in `advance`
    while session.race.t < scene.at - SETTLE_S:
        session.step()
    view.follow(scene.car)
    view.set_view(scene.view)
    if scene.page:
        view.input("t")
        view.input(scene.page)
    for key in scene.keys:
        view.input(key)
    view.before = view.now = view._snapshot()
    for _ in range(round(SETTLE_S / session.sim.dt)):
        view.advance(session.sim.dt)
    if scene.place:
        view.point(_beside(view.now[scene.car], scene.place))
    if not scene.panels:
        for panel in view.hud.panels:
            panel.root.hide()
    return view


def _beside(pose, place: tuple[float, ...]) -> cameras.Shot:
    """A camera on its own legs, at `place` from the car with this pose."""
    x, y, height, heading, climb, lean = pose[:6]
    right, _, ahead = cameras.car_axes(heading, climb, lean)
    car, (forth, side, up, wide, aim_forth, aim_side) = np.array([x, height, y]), place
    at = car + forth * ahead + side * right + np.array([0.0, up, 0.0])
    way = car + aim_forth * ahead + aim_side * right + np.array([0.0, AIM_UP_M, 0.0]) - at
    down = np.degrees(np.arctan2(-way[1], np.hypot(way[0], way[2])))
    return cameras.Shot(tuple(map(float, at)), (float(down), float(np.degrees(np.arctan2(way[0], way[2]))), 0.0), wide, 0.3)


def picture(app) -> Image.Image:
    shot = app.win.getScreenshot()
    size = shot.getXSize(), shot.getYSize()
    return Image.frombytes("RGB", size, bytes(shot.getRamImageAs("RGB"))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def take(name: str) -> None:
    app = open_window(name, offscreen=True)
    open_scene(STILLS[name], "Race: ")
    for _ in range(3):
        app.step()
    picture(app).save(IMAGES / f"{name}.jpg", quality=90)


def film(part: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    app, scene = open_window(part, offscreen=True), FILM[part]
    view = open_scene(scene)
    for k in range(round(scene.seconds * FPS)):
        view.advance(1 / FPS)
        app.step()
        picture(app).save(folder / f"{part}_{k:04d}.jpg", quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", help=", ".join(STILLS) + "; with --film: " + ", ".join(FILM))
    parser.add_argument("--film", type=Path, metavar="folder")
    args = parser.parse_args()
    if args.film and args.name is None:
        parser.error("--film needs a part: " + ", ".join(FILM))   # one window for each program
    quality.choose("high")
    if args.film:
        scenery.WINDOW_SIZE = (1280, 720)
        film(args.name, args.film)
    elif args.name:
        take(args.name)
    else:
        import subprocess
        import sys
        for name in STILLS:
            subprocess.run([sys.executable, __file__, name], check=True)


if __name__ == "__main__":
    main()
