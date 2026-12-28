"""The timing tower at the left, as on television: place, team colour, who it is, one column and the tyre. A click on a row follows that
car, a click on the heading changes the column. Sessions that are not races get two lines per car instead (`tall`)."""
from __future__ import annotations

import numpy as np
from panda3d.core import NodePath

from . import style
from .timing import COLUMNS, NEXT_COLUMN, OUT, PIT, Row, cell, short_name, step_towards
from .widgets import Label, Panel, Shape

WIDTH, HEAD, ROW_H, TIGHT_ROW_H = 264.0, 76.0, 30.0, 27.0
MANY = 18                # cars from which rows are tight
TALL_WIDTH, TALL_HEAD, TALL_ROW_H = 404.0, 92.0, 56.0
FOOT = 6.0
PLACE_X, TEAM_X, NAME_X, NAME_W, FIGURE_X, TYRE_X = 32.0, 41.0, 54.0, 92.0, 226.0, 246.0
TAG_GAP, TAG_W = 4.0, 46.0          # of a penalty, which hangs on the right edge
CATCHING = 1.0           # s to the car ahead from which it can be attacked


class Tower(Panel):
    def __init__(self, title: str, n_cars: int, tints, follow, tall: bool = False):
        """`tints`: (body, accent) colour of every car. `follow`: called with the car whose row was clicked."""
        self.row_h = TALL_ROW_H if tall else TIGHT_ROW_H if n_cars >= MANY else ROW_H
        self.tall, self.tints, self.follow = tall, tints, follow
        self.head = TALL_HEAD if tall else HEAD
        size = (TALL_WIDTH if tall else WIDTH, self.head + n_cars * self.row_h + FOOT)
        super().__init__("tower", (0, 0), (style.EDGE, style.EDGE), size)
        self.view, self._shown = next(iter(COLUMNS)), None
        self._y = None  # where each car's row is drawn
        self._slots = np.zeros(n_cars)
        self._todo: list[tuple[Row, bool]] = []
        Shape().rect(0, 0, *size, style.INK, style.RADIUS).rect(0, self.head - 1, size[0], 1, style.FAINT).node(self.root)
        if tall:
            Label(self.root, style.PAD, 26, 20, title, style.MUTED, width=size[0] - 2 * style.PAD)
        line = 62 if tall else 27
        self.caption = Label(self.root, style.PAD, line + 1, 20, "LAP", style.MUTED)
        self.lap = Label(self.root, style.PAD + 46, line, 30, "", face="bold")
        self.side = Label(self.root, size[0] - style.PAD, line + 1, 18, "", style.MUTED, align="right", width=size[0] - 184)
        self.column = Label(self.root, FIGURE_X, 60, 13, "", style.MUTED, align="right")
        self.rows = [_RowView(self, c) for c in range(n_cars)]

    def change_column(self) -> None:
        self.view = NEXT_COLUMN[self.view]
        self.show(*self._shown)
        self.advance(0.0, at_once=len(self.rows))

    def show(self, rows: list[Row], followed: int, lap: tuple[str, str], side: str) -> None:
        """New contents. They are drawn over the next frames, a few rows at a time. `side`: only for sessions that are not races."""
        self._shown = (rows, followed, lap, side)
        self.caption.set(lap[0])
        self.lap.set(lap[1])
        if self.tall:
            self.side.set(side)
        else:
            self.column.set(COLUMNS[self.view])
        self.regions = {} if self.tall else {"columns": ((0, 0, self.size[0], self.head), self.change_column)}
        for k, row in enumerate(rows):
            self._slots[row.car] = k * self.row_h
            place = (0, self.head + k * self.row_h, self.size[0], self.row_h)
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
            view.move(self.head + y)


class _RowView:
    """Draws one car. What rarely changes is one flat piece; only the column is set anew all the time."""

    def __init__(self, tower: Tower, car: int):
        self.tower, self.car = tower, car
        self.path: NodePath = tower.root.attachNewNode(f"row {car}")
        self.figure: Label | None = None
        self._shown, self._y = None, None

    def move(self, y: float) -> None:
        if y != self._y:
            self._y = y
            self.path.setPos(0, -y, 0)

    def show(self, row: Row, chosen: bool) -> None:
        looks = (row.place, row.name, row.code, row.tyre, row.status, row.helped, row.penalty, row.detail, row.detail_right,
                 row.fastest, chosen)
        if looks != self._shown:
            self._shown = looks
            self.path.getChildren().detach()
            (self._draw_tall if self.tower.tall else self._draw)(row, chosen)
        if self.tower.tall:
            self.figure.set(row.gap)
        else:
            self.figure.set(cell(row, self.tower.view), self._tint(row, chosen))

    def _inks(self, row: Row, chosen: bool) -> tuple:
        """(ink, softer ink, opacity)"""
        dim = 0.45 if row.status == OUT and not chosen else 1.0
        if chosen:
            return style.DARK_TEXT, style.mix(style.DARK_TEXT, style.MUTED, 0.35), dim
        return (*style.PAPER[:3], dim), (*style.MUTED[:3], dim), dim

    def _draw(self, row: Row, chosen: bool) -> None:
        fixed, h, y = self.path.attachNewNode("fixed"), self.tower.row_h, self.tower.row_h / 2
        ink, soft, dim = self._inks(row, chosen)
        shape, (body, accent) = Shape(), self.tower.tints[self.car]
        if chosen:
            shape.rect(3, 1, WIDTH - 6, h - 2, style.PAPER, 4)
        shape.rect(TEAM_X, 6, 4, h - 12, (*body[:3], dim)).rect(TEAM_X + 4, 6, 2, h - 12, (*accent[:3], dim))
        if row.helped:  # the rules drive for the AI at this moment: the list of keys explains it
            shape.disc(NAME_X + NAME_W + 4, y, 3.5, style.AMBER if not chosen else (0.80, 0.45, 0.0, 1.0))
        if row.penalty:
            shape.rect(WIDTH + TAG_GAP, 3, TAG_W, h - 6, style.RED, 4)
        shape.node(fixed)
        Label(fixed, PLACE_X, y, 18, "" if row.place is None else str(row.place), soft, "bold", "right")
        name = Label(fixed, NAME_X, y, 19, short_name(row), ink, "bold", width=NAME_W)
        if row.code and short_name(row) == row.code:     # two cars of a team have the same
            Label(fixed, NAME_X + name.drawn_width + 7, y, 15, str(row.number), soft)
        if row.tyre in style.TYRES and row.status != OUT:
            letter, tint = style.TYRES[row.tyre]
            Label(fixed, TYRE_X, y, 18, letter, _readable(tint, chosen), "bold", "center")
        if row.penalty:
            Label(fixed, WIDTH + TAG_GAP + TAG_W / 2, y, 16, row.penalty, style.PAPER, "bold", "center", width=TAG_W - 6)
        fixed.flattenStrong()
        self.figure = Label(self.path, FIGURE_X, y, 17, "", ink, "figures", "right", width=FIGURE_X - NAME_X - NAME_W)

    def _draw_tall(self, row: Row, chosen: bool) -> None:
        fixed, y, wide = self.path.attachNewNode("fixed"), 19.0, TALL_WIDTH
        ink, soft, dim = self._inks(row, chosen)
        shape, (body, accent) = Shape(), self.tower.tints[self.car]
        if chosen:
            shape.rect(4, 2, wide - 8, TALL_ROW_H - 4, style.PAPER, 4)
        shape.rect(50, 8, 6, TALL_ROW_H - 16, (*body[:3], dim)).rect(56, 8, 3, TALL_ROW_H - 16, (*accent[:3], dim)).node(fixed)
        Label(fixed, 98, y, 21, str(row.number), ink, "bold", "right")
        Label(fixed, 112, y, 21, row.name, ink, width=132)
        Label(fixed, 112, 40, 16, row.detail, soft, width=200)
        Label(fixed, wide - style.PAD, 40, 16, row.detail_right, soft, "figures", "right")
        fixed.flattenStrong()
        self.figure = Label(self.path, wide - style.PAD, y, 18, "", ink, "figures", "right", width=130)

    def _tint(self, row: Row, chosen: bool) -> tuple:
        """Blue in the pit lane, green while the car ahead is in reach, purple for the fastest lap of all."""
        ink = self._inks(row, chosen)[0]
        if row.status == PIT:
            return _readable(style.BLUE, chosen)
        if self.tower.view == "interval" and row.status == "racing" and (row.drs or _seconds(row.ahead) < CATCHING):
            return _readable(style.GREEN, chosen)
        if self.tower.view == "best" and row.fastest:
            return _readable(style.PURPLE, chosen)
        return ink


def _seconds(text: str) -> float:
    try:
        return float(text)
    except ValueError:  # leader, or a number of laps
        return np.inf


def _readable(tint, chosen: bool) -> tuple:
    """Colours on the light ground of the chosen row are darker."""
    return style.mix(tint, style.DARK_TEXT, 0.45) if chosen else tint
