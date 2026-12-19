"""The timing tower at the left: one row per car, which can be clicked."""
from __future__ import annotations

import numpy as np
from panda3d.core import NodePath

from . import style
from .timing import FINISHED, OUT, PIT, Row, step_towards
from .widgets import Label, Panel, Shape

WIDTH, HEAD = 404.0, 92.0
ROW_H, TIGHT_ROW_H, TALL_ROW_H = 40.0, 34.0, 56.0  # usual, with many cars, with a second line
MANY = 14                # cars from which rows are tight
FOOT, NAME_W = 8.0, 132.0
WORDS = {PIT: "PIT", OUT: "OUT"}


class Tower(Panel):
    def __init__(self, title: str, n_cars: int, tints, follow, tall: bool = False):
        """`tints`: (body, accent) colour of every car. `follow`: called with the car whose row was clicked."""
        self.row_h = TALL_ROW_H if tall else TIGHT_ROW_H if n_cars >= MANY else ROW_H
        size = (WIDTH, HEAD + n_cars * self.row_h + FOOT)
        super().__init__("tower", (0, 0), (style.EDGE, style.EDGE), size)
        self.tall, self.tints, self.follow = tall, tints, follow
        Shape().rect(0, 0, *size, style.INK, style.RADIUS).rect(0, HEAD - 1, WIDTH, 1, style.FAINT).node(self.root)
        Label(self.root, style.PAD, 26, 20, title, style.MUTED, width=WIDTH - 2 * style.PAD)
        self.caption = Label(self.root, style.PAD, 64, 22, "LAP", style.MUTED)
        self.lap = Label(self.root, style.PAD + 48, 62, 34, "", face="bold")
        self.side = Label(self.root, WIDTH - style.PAD, 63, 18, "", style.MUTED, align="right", width=220)
        self.rows = [_RowView(self, c) for c in range(n_cars)]
        self._y = None  # where each car's row is drawn
        self._slots = np.zeros(n_cars)
        self._todo: list[tuple[Row, bool]] = []

    def show(self, rows: list[Row], followed: int, lap: tuple[str, str], side: str) -> None:
        """New contents. They are drawn over the next frames, a few rows at a time."""
        self.caption.set(lap[0])
        self.lap.set(lap[1])
        self.side.set(side)
        self.regions = {}
        for k, row in enumerate(rows):
            self._slots[row.car] = k * self.row_h
            place = (0, HEAD + k * self.row_h, WIDTH, self.row_h)
            self.regions[f"car {row.car}"] = (place, lambda c=row.car: self.follow(c))
        if self._y is None:
            self._y = self._slots.copy()
        self._todo = [(row, row.car == followed) for row in rows]

    def advance(self, dt: float, at_once: int = 4) -> None:
        work, self._todo = self._todo[:at_once], self._todo[at_once:]
        for row, chosen in work:
            self.rows[row.car].show(row, chosen)
        if self._y is None:
            return
        self._y = step_towards(self._y, self._slots, dt)
        for view, y in zip(self.rows, self._y):
            view.move(HEAD + y)


class _RowView:
    """Draws one car. What rarely changes is one flat piece; only the gap is set anew all the time."""

    def __init__(self, tower: Tower, car: int):
        self.tower, self.car = tower, car
        self.path: NodePath = tower.root.attachNewNode(f"row {car}")
        self.fixed = self.path.attachNewNode("fixed")
        self.line = tower.row_h / 2 if not tower.tall else 19.0
        edge = WIDTH - style.PAD if tower.tall else WIDTH - 64
        self.gap = None
        self._edge, self._shown, self._y = edge, None, None

    def move(self, y: float) -> None:
        if y != self._y:
            self._y = y
            self.path.setPos(0, -y, 0)

    def show(self, row: Row, chosen: bool) -> None:
        looks = (row._replace(gap=""), chosen)
        if looks != self._shown:
            self._shown = looks
            self._draw(row, chosen)
        text = WORDS.get(row.status, row.gap) if not self.tower.tall else row.gap
        self.gap.set(text)

    def _draw(self, row: Row, chosen: bool) -> None:
        self.path.getChildren().detach()
        self.fixed = self.path.attachNewNode("fixed")
        dim = 0.45 if row.status == OUT and not chosen else 1.0
        ink = style.DARK_TEXT if chosen else (*style.PAPER[:3], dim)
        soft = style.mix(style.DARK_TEXT, style.MUTED, 0.35) if chosen else (*style.MUTED[:3], dim)
        h, y = self.tower.row_h, self.line
        shape, (body, accent) = Shape(), self.tower.tints[self.car]
        if chosen:
            shape.rect(4, 2, WIDTH - 8, h - 4, style.PAPER, 4)
        shape.rect(50, 8, 6, h - 16, (*body[:3], dim)).rect(56, 8, 3, h - 16, (*accent[:3], dim))
        if row.tyre in style.TYRES and row.status != OUT:
            self._tyre(shape, row, chosen)
        if row.helped:  # the rules drive for the AI at this moment: the list of keys explains it
            shape.disc(118 + NAME_W, y, 4.5, style.AMBER if not chosen else (0.80, 0.45, 0.0, 1.0))
        shape.node(self.fixed)
        Label(self.fixed, 40, y, 20, "" if row.place is None else str(row.place), soft, "bold", "right")
        Label(self.fixed, 98, y, 21, str(row.number), ink, "bold", "right")
        Label(self.fixed, 112, y, 21, row.name, ink, width=NAME_W)
        if self.tower.tall:
            Label(self.fixed, 112, 40, 16, row.detail, soft, width=200)
            Label(self.fixed, WIDTH - style.PAD, 40, 16, row.detail_right, soft, "figures", "right")
        if row.tyre in style.TYRES and row.status != OUT:
            letter, tint = style.TYRES[row.tyre]
            Label(self.fixed, WIDTH - 42, y, 15, letter, style.PAPER if chosen else tint, "bold", "center")
            if row.stops:
                Label(self.fixed, WIDTH - 10, y, 15, str(row.stops), soft, "bold", "right")
        self.fixed.flattenStrong()
        waiting = row.status == PIT
        tint = style.DARK_TEXT if chosen else style.BLUE if waiting else ink if row.status != FINISHED else soft
        self.gap = Label(self.path, self._edge, y, 18, "", tint, "figures", "right", width=84 if not self.tower.tall else 130)

    def _tyre(self, shape: Shape, row: Row, chosen: bool) -> None:
        x, tint = WIDTH - 42, style.TYRES[row.tyre][1]
        if chosen:
            shape.disc(x, self.line, 14.5, style.DARK_TEXT, 36)
        shape.ring(x, self.line, 13, 10.2, tint)
