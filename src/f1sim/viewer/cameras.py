"""Where the camera stands in each view, and which car a click on the picture means. No graphics library here.

World axes are the viewer's: x, up, y. A car's own axes are x right, y up, z forward. A pose of a car is
(x, y, height, heading, climb, lean), with climb and lean as rise per metre.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

ONBOARD, CHASE, TRACKSIDE, HELICOPTER = "onboard", "chase", "trackside", "helicopter"   # the last two: tv_cameras.py
VIEWS = (ONBOARD, CHASE, TRACKSIDE, HELICOPTER)
DRIVING_VIEWS = (ONBOARD, CHASE)     # those that a person can drive from

# The camera on the bar above the driver's head, over the engine's air intake: just before its housing
ONBOARD_AT, ONBOARD_DOWN_DEG, ONBOARD_FOV, ONBOARD_NEAR_M = (0.0, 1.12, -0.17), 8.0, 84.0, 0.12
CHASE_BACK_M, CHASE_UP_M, CHASE_AIM_UP_M, CHASE_FOV = 9.0, 3.0, 1.0, 75.0
CHASE_TURN_RATE = 6.0      # 1/s, how quickly the camera swings behind the car
WIDEST = 16 / 9            # shape of the window up to which a view keeps its angle across
FAR_NEAR_M = 0.5           # nearest thing drawn in the other views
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


def for_window(shot: Shot, aspect: float) -> Shot:
    """A wider window shows more at both sides, instead of less at the top, where the lights of a start hang."""
    if aspect <= WIDEST:
        return shot
    return shot._replace(fov=float(2 * np.degrees(np.arctan(np.tan(np.radians(shot.fov) / 2) * aspect / WIDEST))))


def car_axes(heading: float, climb: float, lean: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors (right, up, ahead) of a car in world coordinates. `lean` is the rise towards its left."""
    ahead = np.array([np.cos(heading), climb, np.sin(heading)])
    right = np.array([np.sin(heading), -lean, -np.cos(heading)])
    ahead /= np.linalg.norm(ahead)
    right -= (right @ ahead) * ahead
    right /= np.linalg.norm(right)
    return right, np.cross(ahead, right), ahead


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
