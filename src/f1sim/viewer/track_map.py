"""The circuit from above with every car on it: three sectors, pit lane, flags, and the safety car while it is out.

The layout (`fit`, `room`, `ribbon`) is plain arithmetic; `TrackMap` draws it. It reads the race and changes nothing.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.control import SAFETY_CAR, SC_ENDING, VSC, VSC_ENDING

from . import style
from .timing import OUT
from .widgets import Label, Panel, Shape

WIDTH, LEAST_H, MOST_H = 440.0, 190.0, 330.0
GAP, HEAD_H, INSIDE, TAG_H = 12.0, 32.0, 20.0, 26.0
ROAD_W, LINE_W, PIT_W = 9.0, 3.5, 2.5
STEP_M = 25.0                      # between two points of the drawing
SECTORS = ((0.94, 0.30, 0.30, 1.0), (0.32, 0.62, 1.0, 1.0), (0.98, 0.84, 0.22, 1.0))   # red, blue and yellow, as on television
ROAD, PIT = (0.20, 0.22, 0.27, 1.0), (0.62, 0.66, 0.72, 0.9)
DOT, FIRST_DOT, OWN_DOT = 6.5, 8.0, 9.5
SAFETY = "SC"
TURNS = tuple(range(0, 180, 15))   # degrees that a map may be turned by to fill its place
WORTH_TURNING = 1.15               # a map stays with north up unless it gets this much larger


class Fit(NamedTuple):
    """From metres to dp: turned, scaled, and moved."""
    turn: np.ndarray               # 2 x 2
    scale: float
    shift: np.ndarray

    def __call__(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=float) @ self.turn.T) * (self.scale, -self.scale) + self.shift


def fit(points: np.ndarray, x: float, y: float, w: float, h: float) -> Fit:
    """The largest map of these points in a place of w by h."""
    best = None
    for degrees in TURNS:
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        turn = np.array([[c, -s], [s, c]])
        turned = points @ turn.T
        low, high = turned.min(axis=0), turned.max(axis=0)
        scale = float(min(w / (high[0] - low[0]), h / (high[1] - low[1])))
        if best is None or scale > best.scale * (WORTH_TURNING if degrees and best.turn[0, 0] == 1 else 1):
            middle = (low + high) / 2 * (scale, -scale)
            best = Fit(turn, scale, np.array([x + w / 2, y + h / 2]) - middle)
    return best


def room(wide: float, below_left: float, right_taken: bool, foot: tuple[float, float]) -> tuple[float, float, float] | None:
    """(x, y, height) of the map in a window `wide` dp across, or None where there is no place for it.

    `below_left`: where the timing tower ends. `foot`: left and upper edge of the driver's panel in the middle at the bottom.
    """
    floor = style.SCREEN_H - style.EDGE
    left, right = style.EDGE, wide - style.EDGE - WIDTH
    under = floor if left + WIDTH + GAP <= foot[0] else foot[1] - GAP    # a narrow window: above the driver's panel, which is in the middle
    height = min(under - below_left - GAP, MOST_H)
    if height >= LEAST_H:
        return left, under - height, height
    return None if right_taken else (right, under - MOST_H, MOST_H)


def ribbon(shape: Shape, points: np.ndarray, width: float, tints, closed: bool = False) -> None:
    """A line of this width through the points, joined at every one. `tints`: one colour, or one for each piece."""
    ahead = np.diff(np.vstack([points[-1:], points, points[:1]]) if closed else np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]]), axis=0)
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    along = ahead[:-1] + ahead[1:]
    along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    side = np.column_stack([-along[:, 1], along[:, 0]]) * width / 2
    n, pieces = len(points), len(points) if closed else len(points) - 1
    i, j = np.arange(pieces), (np.arange(pieces) + 1) % n
    colours = np.broadcast_to(np.atleast_2d(tints), (pieces, 4))
    corners = np.stack([points[i] + side[i], points[j] + side[j], points[j] - side[j], points[i] - side[i]], axis=1)
    k = 4 * np.arange(pieces)[:, None]
    shape.add(corners.reshape(-1, 2), np.repeat(colours, 4, axis=0), np.vstack([k + (0, 1, 2), k + (0, 2, 3)]))


class TrackMap(Panel):
    """`tints`: (body, accent) of every car. `advance` once a frame."""

    def __init__(self, view, tints):
        super().__init__("map", (0, 0), layer=1)
        self.view, self.tints, self.wanted = view, tints, True
        track = view.track
        self.length = track.length
        self.stations = np.linspace(0, track.length, max(int(track.length / STEP_M), 12), endpoint=False)
        self.centre = np.column_stack([np.interp(self.stations, track.s, track.centre[:, k], period=track.length) for k in (0, 1)])
        race = getattr(view.session, "race", None)
        self.control, self.in_race = getattr(view.session, "control", None), race is not None
        pits = race.pits if race is not None else None
        self.pit = np.column_stack([pits.lane.x, pits.lane.y])[::4] if pits is not None else None
        self._laid, self._flags, self._look, self.dots = None, None, None, []
        self.visible = False

    def place(self, below_left: float, right_taken: bool, foot: tuple[float, float], wide: float) -> None:
        """Move to where there is room, and draw the map anew if that changed its size."""
        found = room(wide, below_left, right_taken, foot) if self.wanted else None
        self.visible = found is not None
        if found is None or found == self._laid:
            return
        self._laid = found
        x, y, height = found
        self.offset, self.size = (x, y), (WIDTH, height)
        self.arrange()
        self._draw()

    # ---------------------------------------------------------------- what stands still

    def _draw(self) -> None:
        self.root.getChildren().detach()
        self.highlight = self.root.attachNewNode("highlight")
        everything = self.centre if self.pit is None else np.vstack([self.centre, self.pit])
        self.fit = fit(everything, INSIDE, HEAD_H + TAG_H, WIDTH - 2 * INSIDE, self.size[1] - HEAD_H - TAG_H - INSIDE)
        self.line = self.fit(self.centre)
        ground = Shape().rect(0, 0, *self.size, style.INK, style.RADIUS)
        for k, tint in enumerate(SECTORS):
            ground.rect(WIDTH - 178 + k * 56, 16, 14, 4, tint)
            Label(self.root, WIDTH - 160 + k * 56, 18, 15, f"S{k + 1}", style.MUTED)
        Label(self.root, style.PAD, 18, 15, "TRACK MAP", style.MUTED)
        if self.pit is not None:
            ribbon(ground, self.fit(self.pit), PIT_W, PIT)
        ribbon(ground, self.line, ROAD_W, ROAD, closed=True)
        sector = np.minimum((3 * (self.stations + STEP_M / 2) / self.length).astype(int), 2)
        ribbon(ground, self.line, LINE_W, np.array(SECTORS)[sector], closed=True)
        self._finish_line(ground)
        ground.node(self.root).setBin("fixed", self.layer - 1)
        self.warned, self._flags, self._look = self.root.attachNewNode("flags"), None, None
        self.cars = self.root.attachNewNode("cars")

    def _finish_line(self, shape: Shape) -> None:
        along = self.line[1] - self.line[-1]
        along = along / max(np.hypot(*along), 1e-9)
        side = np.array([-along[1], along[0]])
        ends = np.array([self.line[0] + 10 * side, self.line[0] - 10 * side])
        ribbon(shape, ends, 3.5, style.PAPER)

    # ---------------------------------------------------------------- what moves

    def advance(self) -> None:
        if not self._visible:
            return
        view, rows = self.view, self.view.hud.rows
        self._show_flags()
        on = tuple(row.car for row in rows if row.status != OUT or not self.in_race)
        look = (view.followed, on)
        if look != self._look:
            self._look = look
            self._make_dots(on, rows)
        poses = view.before[:, :2] + view.play.blend * (view.now[:, :2] - view.before[:, :2])
        for (x, y), dot in zip(self.fit(poses), self.dots):
            if dot is not None:
                dot.setPos(x, -y, 0)
        self._place_safety_car()

    def _make_dots(self, on: tuple[int, ...], rows) -> None:
        """The followed car is the largest and on top, then the leader."""
        self.cars.getChildren().detach()
        self.dots = [None] * len(self.tints)
        for place, c in reversed(list(enumerate(on))):
            if c != self.view.followed:
                self.dots[c] = self._dot(c, FIRST_DOT if place == 0 else DOT, style.PAPER if place == 0 else (0.0, 0.0, 0.0, 0.85))
        self.safety = self.cars.attachNewNode("safety car")
        Shape().rect(-15, -10, 30, 20, style.AMBER, 4).node(self.safety)
        Label(self.safety, 0, 0, 14, SAFETY, style.DARK_TEXT, "bold", "center")
        self.safety.hide()
        me = self.view.followed
        if me in on:
            self.dots[me] = self._dot(me, OWN_DOT, style.PAPER)
            number = str(next(row.number for row in rows if row.car == me))
            wide = 12 + 10 * len(number)
            Shape().rect(-wide / 2, -32, wide, 19, style.PAPER, 4).node(self.dots[me])
            Label(self.dots[me], 0, -22.5, 15, number, style.DARK_TEXT, "bold", "center")

    def _dot(self, c: int, radius: float, edge):
        node, (body, accent) = self.cars.attachNewNode(f"dot {c}"), self.tints[c]
        Shape().disc(0, 0, radius + 1.8, edge).disc(0, 0, radius, (*body[:3], 1)).disc(0, 0, 0.38 * radius, (*accent[:3], 1)).node(node)
        return node

    def _place_safety_car(self) -> None:
        out = self.control is not None and self.control.state in (SAFETY_CAR, SC_ENDING) and np.isfinite(self.control.safety_car_s)
        if not out:
            self.safety.hide()
            return
        x, y = self.fit(self.view.track.pose_at(self.control.safety_car_s)[:2])
        self.safety.setPos(x, -y, 0)
        self.safety.show()

    def _show_flags(self) -> None:
        """Yellow where a flag is shown, all round under a safety car."""
        if self.control is None:
            return
        slow = self.control.state in (VSC, VSC_ENDING, SAFETY_CAR, SC_ENDING)
        flags = (True,) * len(self.control.flags) if slow else tuple(bool(f) for f in self.control.flags)
        if flags == self._flags:
            return
        self._flags = flags
        self.warned.getChildren().detach()
        shape, n = Shape(), len(flags)
        for k in np.flatnonzero(flags):
            inside = np.flatnonzero((self.stations >= k * self.length / n - STEP_M) & (self.stations <= (k + 1) * self.length / n + STEP_M))
            ribbon(shape, self.line[inside], ROAD_W, style.AMBER)
        if any(flags):
            shape.node(self.warned)
