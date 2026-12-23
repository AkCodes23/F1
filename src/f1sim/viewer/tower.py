"""The timing tower at the left: one row per car, which can be clicked. A click on its heading changes the columns."""
from __future__ import annotations

import numpy as np
from panda3d.core import NodePath

from . import style
from .timing import COLUMNS, FINISHED, NEXT_COLUMNS, OUT, PIT, Row, cells, step_towards
from .widgets import Label, Panel, Shape

WIDTH, HEAD = 404.0, 92.0   # of sessions that are not races
RACE_HEAD, BESIDE = 118.0, 380.0  # with the names of the columns; all that is not a column
COLUMN_W = {"AHEAD": 92.0, "LEADER": 84.0, "LAST LAP": 92.0, "BEST LAP": 92.0}
ROW_H, TIGHT_ROW_H, TALL_ROW_H = 40.0, 34.0, 56.0  # usual, with many cars, with a second line
MANY = 14                # cars from which rows are tight
FOOT, NAME_W = 8.0, 132.0
NAME_X = 142.0           # in a race, beside the places won or lost
CATCHING, CATCH_S = 1.0, 0.1  # s to the car ahead from which it can be attacked, and a change worth a mark


class Tower(Panel):
    def __init__(self, title: str, n_cars: int, tints, follow, tall: bool = False):
        """`tints`: (body, accent) colour of every car. `follow`: called with the car whose row was clicked."""
        self.row_h = TALL_ROW_H if tall else TIGHT_ROW_H if n_cars >= MANY else ROW_H
        self.tall, self.tints, self.follow, self.title = tall, tints, follow, title
        self.head = HEAD if tall else RACE_HEAD
        self._height = self.head + n_cars * self.row_h + FOOT
        super().__init__("tower", (0, 0), (style.EDGE, style.EDGE), (WIDTH, self._height))
        self.view, self._kept, self._shown = "gaps", None, None   # kept: the columns to go back to after a start
        self._y = None  # where each car's row is drawn
        self._slots = np.zeros(n_cars)
        self._todo: list[tuple[Row, bool]] = []
        self._frame = self.root.attachNewNode("frame")
        self._lay_out()

    @property
    def edges(self) -> dict[str, float]:
        """Right edge of every column."""
        names = COLUMNS[self.view]
        return dict(zip(names, NAME_X + NAME_W + 8 + np.cumsum([COLUMN_W[name] for name in names])))

    def _lay_out(self) -> None:
        """The frame and empty rows, as wide as the columns ask for."""
        wide = WIDTH if self.tall else BESIDE + sum(COLUMN_W[name] for name in COLUMNS[self.view])
        self.size = (wide, self._height)
        self._frame.removeNode()
        self._frame = frame = self.root.attachNewNode("frame")
        Shape().rect(0, 0, *self.size, style.INK, style.RADIUS).rect(0, self.head - 1, wide, 1, style.FAINT).node(frame)
        Label(frame, style.PAD, 26, 20, self.title, style.MUTED, width=wide - 2 * style.PAD)
        self.caption = Label(frame, style.PAD, 64, 22, "LAP", style.MUTED)
        self.lap = Label(frame, style.PAD + 48, 62, 34, "", face="bold")
        self.side = Label(frame, wide - style.PAD, 63, 18, "", style.MUTED, align="right", width=wide - 184)
        if not self.tall:
            for name, edge in self.edges.items():
                Label(frame, edge, 100, 14, name, style.MUTED, align="right")
            Label(frame, wide - 50, 100, 14, "TYRE", style.MUTED, align="center")
        self.rows = [_RowView(self, c, frame) for c in range(len(self._slots))]

    def change_columns(self) -> None:
        self._change_to(NEXT_COLUMNS[self.view])

    def on_grid(self, waiting: bool) -> None:
        """No columns while the lights of a start are on: nobody has a gap yet, and the lamps stay in sight beside the tower."""
        if waiting and self._kept is None:
            self._kept = self.view
            self._change_to("grid")
        elif not waiting and self._kept is not None:
            kept, self._kept = self._kept, None
            if self.view == "grid":     # else somebody has chosen other columns meanwhile
                self._change_to(kept)

    def _change_to(self, view: str) -> None:
        self.view = view
        self._lay_out()
        self.show(*self._shown)
        self.advance(0.0, at_once=len(self.rows))

    def show(self, rows: list[Row], followed: int, lap: tuple[str, str], side: str) -> None:
        """New contents. They are drawn over the next frames, a few rows at a time."""
        self._shown = (rows, followed, lap, side)
        self.caption.set(lap[0])
        self.lap.set(lap[1])
        self.side.set(side)
        self.regions = {} if self.tall else {"columns": ((0, 0, self.size[0], self.head), self.change_columns)}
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
    """Draws one car. What rarely changes is one flat piece; only the columns of figures are set anew all the time."""

    def __init__(self, tower: Tower, car: int, parent: NodePath):
        self.tower, self.car = tower, car
        self.path: NodePath = parent.attachNewNode(f"row {car}")
        self.line = tower.row_h / 2 if not tower.tall else 19.0
        self.figures: list[Label] = []
        self._shown, self._y = None, None

    def move(self, y: float) -> None:
        if y != self._y:
            self._y = y
            self.path.setPos(0, -y, 0)

    def show(self, row: Row, chosen: bool) -> None:
        looks = (row._replace(gap="", ahead="", last="", best="", closing=_trend(row.closing)), chosen)
        if looks != self._shown:
            self._shown = looks
            self._draw(row, chosen)
        texts = (row.gap,) if self.tower.tall else cells(row, self.tower.view)
        for label, text in zip(self.figures, texts):
            label.set(text)
        if self.figures and not self.tower.tall:
            self.figures[0].set(texts[0], self._ahead_tint(row, chosen))

    def _draw(self, row: Row, chosen: bool) -> None:
        self.path.getChildren().detach()
        fixed, wide = self.path.attachNewNode("fixed"), self.tower.size[0]
        dim = 0.45 if row.status == OUT and not chosen else 1.0
        ink = style.DARK_TEXT if chosen else (*style.PAPER[:3], dim)
        soft = style.mix(style.DARK_TEXT, style.MUTED, 0.35) if chosen else (*style.MUTED[:3], dim)
        h, y = self.tower.row_h, self.line
        shift = 0.0 if self.tower.tall else NAME_X - 112.0
        shape, (body, accent) = Shape(), self.tower.tints[self.car]
        if chosen:
            shape.rect(4, 2, wide - 8, h - 4, style.PAPER, 4)
        shape.rect(50 + shift, 8, 6, h - 16, (*body[:3], dim)).rect(56 + shift, 8, 3, h - 16, (*accent[:3], dim))
        if row.helped:  # the rules drive for the AI at this moment: the list of keys explains it
            shape.disc(118 + shift + NAME_W, y, 4.5, style.AMBER if not chosen else (0.80, 0.45, 0.0, 1.0))
        tyre = row.tyre in style.TYRES and row.status != OUT and not self.tower.tall
        if tyre:
            self._tyre(shape, row, chosen)
        if not self.tower.tall:
            self._trend(shape, row, chosen)
        shape.node(fixed)
        Label(fixed, 40, y, 20, "" if row.place is None else str(row.place), soft, "bold", "right")
        Label(fixed, 98 + shift, y, 21, str(row.number), ink, "bold", "right")
        Label(fixed, 112 + shift, y, 21, row.name, ink, width=NAME_W)
        if self.tower.tall:
            Label(fixed, 112, 40, 16, row.detail, soft, width=200)
            Label(fixed, wide - style.PAD, 40, 16, row.detail_right, soft, "figures", "right")
        elif row.gained and row.status != OUT:
            Label(fixed, 46, y, 14, f"{row.gained:+d}", _readable(style.GREEN if row.gained > 0 else style.RED, chosen), "bold")
        if tyre:
            self._tyre_words(fixed, row, chosen, soft)
        fixed.flattenStrong()
        self._columns(row, chosen, ink, soft)

    def _columns(self, row: Row, chosen: bool, ink, soft) -> None:
        y = self.line
        if self.tower.tall:
            self.figures = [Label(self.path, WIDTH - style.PAD, y, 18, "", soft if row.status == FINISHED else ink, "figures", "right", width=130)]
            return
        tints = {"AHEAD": ink, "LEADER": soft, "BEST LAP": _readable(style.PURPLE, chosen) if row.fastest else soft,
                 "LAST LAP": _readable(style.PURPLE if row.fastest else style.GREEN, chosen) if row.personal_best else ink}
        self.figures = [Label(self.path, edge, y, 18, "", tints[name], "figures", "right", width=COLUMN_W[name] - 14)
                        for name, edge in self.tower.edges.items()]

    def _ahead_tint(self, row: Row, chosen: bool) -> tuple:
        """Green while the car ahead is in reach, blue in the pit lane."""
        if row.status == PIT:
            return _readable(style.BLUE, chosen)
        if row.status == "racing" and (row.drs or _seconds(row.ahead) < CATCHING):
            return _readable(style.GREEN, chosen)
        return style.DARK_TEXT if chosen else (*style.PAPER[:3], 0.45 if row.status == OUT else 1.0)

    def _trend(self, shape: Shape, row: Row, chosen: bool) -> None:
        """An arrow before the time to the car ahead: green and up while it shrinks, red and down while it grows."""
        way = _trend(row.closing)
        if not way or row.status != "racing" or "AHEAD" not in self.tower.edges:
            return
        x, y = self.tower.edges["AHEAD"] - COLUMN_W["AHEAD"] + 12, self.line
        tint = _readable(style.GREEN if way < 0 else style.RED, chosen)
        shape.polygon([(x - 5, y - 4 * way), (x + 5, y - 4 * way), (x, y + 4 * way)], tint)

    def _tyre(self, shape: Shape, row: Row, chosen: bool) -> None:
        x, tint = self.tower.size[0] - 66, style.TYRES[row.tyre][1]
        if chosen:
            shape.disc(x, self.line, 14.5, style.DARK_TEXT, 36)
        shape.ring(x, self.line, 13, 10.2, tint)

    def _tyre_words(self, fixed: NodePath, row: Row, chosen: bool, soft) -> None:
        """The compound, the laps on this set and, at the edge, the stops made."""
        (letter, tint), wide, y = style.TYRES[row.tyre], self.tower.size[0], self.line
        Label(fixed, wide - 66, y, 15, letter, style.PAPER if chosen else tint, "bold", "center")
        Label(fixed, wide - 47, y, 15, str(row.age), soft, "bold")
        if row.stops:
            Label(fixed, wide - 10, y, 13, f"P{row.stops}", soft, "bold", "right")


def _trend(change: float) -> int:
    return 0 if np.isnan(change) or abs(change) < CATCH_S else int(np.sign(change))


def _seconds(text: str) -> float:
    try:
        return float(text)
    except ValueError:  # leader, or a number of laps
        return np.inf


def _readable(tint, chosen: bool) -> tuple:
    """Colours on the light ground of the chosen row are darker."""
    return style.mix(tint, style.DARK_TEXT, 0.45) if chosen else tint
