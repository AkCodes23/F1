"""Where the camera stands in each view, and which car a click on the picture means. No graphics library here.

World axes are the viewer's: x, up, y. A car's own axes are x right, y up, z forward. A pose of a car is
(x, y, height, heading, climb, lean), with climb and lean as rise per metre.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

ONBOARD, CHASE, TRACKSIDE = "onboard", "chase", "trackside"
VIEWS = (ONBOARD, CHASE, TRACKSIDE)

# On the T-bar above the driver's head, over the engine's air intake
ONBOARD_AT, ONBOARD_DOWN_DEG, ONBOARD_FOV, ONBOARD_NEAR_M = (0.0, 1.22, -0.62), 7.0, 82.0, 0.25
CHASE_BACK_M, CHASE_UP_M, CHASE_AIM_UP_M, CHASE_FOV = 9.0, 3.0, 1.0, 75.0
CHASE_TURN_RATE = 6.0      # 1/s, how quickly the camera swings behind the car
FAR_NEAR_M = 0.5           # nearest thing drawn in the other views
SPOT_EVERY_M, SPOT_OUT_M, SPOT_UP_M = 220.0, 5.0, 10.0
SPOT_WIDTH_M, SPOT_FOV = 26.0, (9.0, 62.0)  # of the world around the car that fills the picture, and the zoom's limits
PICK_LENGTH_M = 2.6        # half a car: how far from its middle a click still hits it
PICK_AT_LEAST = 0.018      # the same on screen, in heights of the window, for cars far away


class Shot(NamedTuple):
    position: tuple[float, float, float]
    rotation: tuple[float, float, float]  # degrees: down, clockwise from above, roll
    fov: float                            # degrees across the picture
    near: float


def car_rotation(heading: float, climb: float, lean: float) -> tuple[float, float, float]:
    return float(-np.degrees(np.arctan(climb))), float(90 - np.degrees(heading)), float(np.degrees(np.arctan(lean)))


def onboard(pose) -> Shot:
    x, y, height, heading, climb, lean = pose
    right, up, ahead = car_axes(heading, climb, lean)
    at = np.array([x, height, y]) + ONBOARD_AT[0] * right + ONBOARD_AT[1] * up + ONBOARD_AT[2] * ahead
    tip = np.radians(ONBOARD_DOWN_DEG)
    return Shot(tuple(map(float, at)), _rotation(right, np.cos(tip) * ahead - np.sin(tip) * up), ONBOARD_FOV, ONBOARD_NEAR_M)


def _level_axes(down: float, turn: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, ahead) of a camera without roll; angles in rad."""
    ahead = np.array([np.sin(turn) * np.cos(down), -np.sin(down), np.cos(turn) * np.cos(down)])
    right = np.array([np.cos(turn), 0.0, -np.sin(turn)])
    return right, np.cross(ahead, right), ahead


def _rotation(right, ahead) -> tuple[float, float, float]:
    """The angles of a camera with these axes."""
    down, turn = np.arcsin(-ahead[1]), np.arctan2(ahead[0], ahead[2])
    level, up, _ = _level_axes(down, turn)
    return tuple(float(np.degrees(a)) for a in (down, turn, np.arctan2(-(right @ up), right @ level)))


def chase(pose, yaw: float) -> Shot:
    """Behind the car; `yaw` is the direction the camera looks, which follows the car's heading smoothly."""
    x, y, height, _, climb, _ = pose
    position = (x - CHASE_BACK_M * np.cos(yaw), height + CHASE_UP_M - CHASE_BACK_M * climb, y - CHASE_BACK_M * np.sin(yaw))
    down = np.degrees(np.arctan2(CHASE_UP_M - CHASE_AIM_UP_M - CHASE_BACK_M * climb, CHASE_BACK_M))
    return Shot(tuple(map(float, position)), (float(down), float(90 - np.degrees(yaw)), 0.0), CHASE_FOV, FAR_NEAR_M)


def trackside(pose, spot) -> Shot:
    """From a fixed place beside the road, turning and zooming with the car."""
    x, y, height = pose[:3]
    to = np.array([x, height + 0.6, y]) - spot
    flat, far = np.hypot(to[0], to[2]), np.linalg.norm(to)
    fov = np.clip(2 * np.degrees(np.arctan2(SPOT_WIDTH_M / 2, far)), *SPOT_FOV)
    return Shot(tuple(map(float, spot)), (float(np.degrees(np.arctan2(-to[1], flat))),
                                          float(np.degrees(np.arctan2(to[0], to[2]))), 0.0), float(fov), FAR_NEAR_M)


def car_axes(heading: float, climb: float, lean: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors (right, up, ahead) of a car in world coordinates. `lean` is the rise towards its left."""
    ahead = np.array([np.cos(heading), climb, np.sin(heading)])
    right = np.array([np.sin(heading), -lean, -np.cos(heading)])
    ahead /= np.linalg.norm(ahead)
    right -= (right @ ahead) * ahead
    right /= np.linalg.norm(right)
    return right, np.cross(ahead, right), ahead


class Spots:
    """Places for the camera beside the track, with the car filmed from the nearest one ahead of or beside it."""

    def __init__(self, track, height: np.ndarray):
        count = max(2, round(track.length / SPOT_EVERY_M))
        self.length, self.s = track.length, np.arange(count) * track.length / count
        self.places = np.array([self._place(track, height, s, k) for k, s in enumerate(self.s)])

    @staticmethod
    def _place(track, height, s: float, k: int) -> tuple[float, float, float]:
        right, left = track.widths_at(s)
        sides = (left + SPOT_OUT_M, -right - SPOT_OUT_M)
        x, y, _ = track.pose_at(s, sides[k % 2])
        return x, float(np.interp(s, track.s, height)) + SPOT_UP_M, y

    def nearest(self, s: float) -> np.ndarray:
        gap = np.abs((self.s - s + self.length / 2) % self.length - self.length / 2)
        return self.places[int(np.argmin(gap))]


def picked(points: np.ndarray, click, zoom: float) -> int | None:
    """The car under a click, or None.

    `points`: (across, up, depth) of every car on screen, in heights of the window from its middle, with the depth in
    metres. `zoom`: how many heights of the window one metre covers at a distance of one metre.
    """
    depth = points[:, 2]
    reach = np.maximum(PICK_LENGTH_M * zoom / np.maximum(depth, 0.1), PICK_AT_LEAST)
    hit = (depth > 0.5) & (np.hypot(points[:, 0] - click[0], points[:, 1] - click[1]) < reach)
    return int(np.argmin(np.where(hit, depth, np.inf))) if hit.any() else None


def on_screen(places: np.ndarray, shot: Shot, aspect: float) -> tuple[np.ndarray, float]:
    """(across, up, depth) of world places as `picked` wants them, and its zoom."""
    down, turn, roll = np.radians(shot.rotation)
    right, up, ahead = _level_axes(down, turn)
    right, up = np.cos(roll) * right - np.sin(roll) * up, np.cos(roll) * up + np.sin(roll) * right
    to = np.asarray(places) - np.array(shot.position)
    zoom = aspect / 2 / np.tan(np.radians(shot.fov) / 2)
    depth = to @ ahead
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    return np.column_stack([zoom * (to @ right) / safe, zoom * (to @ up) / safe, depth]), float(zoom)
