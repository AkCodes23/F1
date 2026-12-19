"""3D track viewer. Run `uv run f1sim-view Suzuka`.

Depends on the headless core; the core never depends on this package.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ursina import EditorCamera, Entity, Text, Ursina, Vec3, application, camera, color, destroy, time, window

from f1sim.car.params import CARS
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.track.road import load_road

from .scenery import draw_track, open_window, save_png, set_haze
from .terrain import drawn_height

RIDE_HEIGHT_M = 3.0
RIDE_LOOK_AHEAD_M = 35.0
RIDE_MAX_SPEED = 85.0      # m/s
RIDE_LATERAL_ACCEL = 25.0  # m/s^2, slows the ride camera in corners
RIDE_RESPONSE = 1.5        # 1/s
OVERVIEW_FOV, RIDE_FOV = 45, 75  # degrees, horizontal
OVERVIEW_MARGIN = 1.15
RIDE_NEAR_M, OVERVIEW_NEAR_M = 0.5, 20.0  # far above, a distant near plane is what tells road from ground
SCREENSHOT_APPROACH_M = 60.0
HELP = "Left/Right: change circuit    Space: ride / overview    Right-drag: orbit    Scroll: zoom    Esc: quit"


class TrackViewer(Entity):
    """Owns the loaded circuit, the two cameras and the on-screen text."""

    def __init__(self, name: str):
        super().__init__()
        self.names = list(CIRCUITS)
        self.parts: list[Entity] = []
        self.riding = False
        self.ride_s, self.ride_speed = 0.0, 0.0
        self.orbit = EditorCamera(rotation_smoothing=0, zoom_speed=2)
        self.panel = Entity(parent=camera.ui, model="quad", color=color.rgba(0.05, 0.06, 0.08, 0.78), origin=(-0.5, 0.5),
                            position=window.top_left + (0.015, -0.015), z=1, scale=(0.80, 0.115))
        self.title = Text(position=window.top_left + (0.03, -0.03), scale=1.6, color=color.white)
        self.subtitle = Text(position=window.top_left + (0.03, -0.085), color=color.white)
        Text(HELP, position=window.bottom_left + (0.03, 0.05), scale=0.8, color=color.white)
        self.load(name)

    def load(self, name: str) -> None:
        for part in self.parts:
            destroy(part)
        self.name_ = name
        road = load_road(name, CARS["f1-2025"])  # today's layouts, with their hills
        self.track, self.height = road.track, drawn_height(road)[0]
        low, high = self.track.centre.min(axis=0), self.track.centre.max(axis=0)
        self.middle, self.extent = (low + high) / 2, high - low
        self.parts = draw_track(road)
        circuit = CIRCUITS[name]
        self.title.text = circuit.title
        self.subtitle.text = f"{self.track.length / 1000:.3f} km" + (f"  -  {circuit.note}" if circuit.note else "")
        self.panel.scale_x = max(0.80, self.subtitle.width + 0.03)
        self.ride_s = self.ride_speed = 0.0
        self.show_ride() if self.riding else self.show_overview()

    def show_overview(self) -> None:
        self.riding = False
        self.orbit.enabled = True
        set_haze(False)
        camera.fov, camera.clip_plane_near = OVERVIEW_FOV, OVERVIEW_NEAR_M
        self.orbit.position = (self.middle[0], 0, self.middle[1])
        self.orbit.rotation = (55, 0, 0)
        # Ursina's fov is horizontal, so the vertical extent is scaled by the aspect ratio.
        fit = max(self.extent[0], self.extent[1] * window.aspect_ratio) / 2 / np.tan(np.radians(OVERVIEW_FOV / 2))
        camera.parent = self.orbit
        camera.rotation = (0, 0, 0)
        camera.position = (0, 0, -OVERVIEW_MARGIN * fit)
        self.orbit.target_z = camera.z

    def show_ride(self) -> None:
        self.riding = True
        self.orbit.enabled = False
        set_haze(True)
        camera.parent = self.parent
        camera.fov, camera.clip_plane_near = RIDE_FOV, RIDE_NEAR_M
        self.place_ride_camera()

    def point(self, s: float, lift: float) -> Vec3:
        x, y, _ = self.track.pose_at(s)
        h = np.interp(s % self.track.length, self.track.s, self.height, period=self.track.length)
        return Vec3(x, float(h) + lift, y)

    def place_ride_camera(self) -> None:
        eye = self.point(self.ride_s, RIDE_HEIGHT_M)
        aim = self.point(self.ride_s + RIDE_LOOK_AHEAD_M, 1.0) - eye
        # Yaw and pitch only: Entity.look_at leaves the camera rolled.
        pitch = np.degrees(np.arctan2(-aim.y, np.hypot(aim.x, aim.z)))
        camera.world_position = eye
        camera.rotation = (float(pitch), float(np.degrees(np.arctan2(aim.x, aim.z))), 0)

    def update(self) -> None:
        if not self.riding:
            return
        bend = abs(np.interp(self.ride_s + RIDE_LOOK_AHEAD_M, self.track.s, self.track.curvature,
                             period=self.track.length))
        target = min(RIDE_MAX_SPEED, float(np.sqrt(RIDE_LATERAL_ACCEL / max(bend, 1e-6))))
        self.ride_speed += (target - self.ride_speed) * min(1.0, RIDE_RESPONSE * time.dt)
        self.ride_s = (self.ride_s + self.ride_speed * time.dt) % self.track.length
        self.place_ride_camera()

    def input(self, key: str) -> None:
        if key in ("left arrow", "right arrow"):
            step = 1 if key == "right arrow" else -1
            self.load(self.names[(self.names.index(self.name_) + step) % len(self.names)])
        elif key == "space":
            self.show_overview() if self.riding else self.show_ride()
        elif key == "escape":
            application.quit()


def save_screenshots(app: Ursina, viewer: TrackViewer, names: list[str], folder: Path, at: float | None = None) -> None:
    for name in names:
        viewer.load(name)
        for label, show in (("overview", viewer.show_overview), ("ride", viewer.show_ride)):
            if label == "ride":  # frame the approach to the tightest corner
                tightest = viewer.track.s[np.argmax(np.abs(viewer.track.curvature))]
                viewer.ride_s = (float(tightest - SCREENSHOT_APPROACH_M) if at is None else at) % viewer.track.length
            show()
            for _ in range(3):
                app.step()
            save_png(app, folder / f"{name}_{label}.png")
        viewer.riding = False


def main() -> None:
    parser = argparse.ArgumentParser(description="View the F1 circuits in 3D.")
    parser.add_argument("track", nargs="?", default="Monza", choices=[*CIRCUITS, "all"], metavar="track",
                        help=f"one of {', '.join(CIRCUITS)} (or 'all' with --screenshots)")
    parser.add_argument("--screenshots", type=Path, metavar="DIR", help="save PNGs off-screen and exit")
    parser.add_argument("--at", type=float, metavar="M", help="ride picture from this distance after the line (with --screenshots)")
    args = parser.parse_args()
    if args.track == "all" and not args.screenshots:
        parser.error("'all' only works with --screenshots")

    app = open_window("F1 RL Sim - tracks", offscreen=bool(args.screenshots))
    viewer = TrackViewer("Monza" if args.track == "all" else args.track)
    if args.screenshots:
        save_screenshots(app, viewer, list(CIRCUITS) if args.track == "all" else [args.track], args.screenshots, args.at)
        return
    app.run()


if __name__ == "__main__":
    main()
