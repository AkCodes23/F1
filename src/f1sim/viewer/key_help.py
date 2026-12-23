"""The list of all keys over the picture (H), made from keys.py each time it is opened."""
from __future__ import annotations

from . import style
from .controls import TOP_LAYER
from .keys import listed
from .widgets import Label, Panel, Shape

COLUMNS, COLUMN_W, GAP = 2, 560.0, 28.0
KEY_W, ROW_H, HEAD_H = 200.0, 32.0, 46.0
TITLE_H, FOOT_H = 74.0, 64.0
HELPER_NOTE = "An amber dot beside a name: the rule-based helper drives for this AI now"


class KeyHelp(Panel):
    def __init__(self, view):
        super().__init__("help", (0.5, 0.5), layer=TOP_LAYER)
        self.view, self.rows = view, {}
        self.visible = False

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, on: bool) -> None:
        if on:
            self.fill()
        Panel.visible.fset(self, on)

    def fill(self) -> None:
        """Draw the keys that work at this moment: which they are depends on whether the person drives."""
        rows = listed(self.view)
        if rows == self.rows:
            return
        self.rows = rows
        columns = share_out(rows)
        tall = max(sum(_height(rows[group]) for group in column) for column in columns)
        self.size = (COLUMNS * COLUMN_W + (COLUMNS - 1) * GAP + 56, TITLE_H + tall + FOOT_H)
        self.offset = (-self.size[0] / 2, -self.size[1] / 2)
        self.root.getChildren().detach()
        self.highlight = self.root.attachNewNode("highlight")
        ground = Shape().rect(0, 0, *self.size, style.INK_SOLID, style.RADIUS)
        Label(self.root, 28, 38, 28, "Keys", face="bold")
        for k, column in enumerate(columns):
            y = TITLE_H
            for group in column:
                y = self._group(ground, group, 28 + k * (COLUMN_W + GAP), y)
        Label(self.root, 28, self.size[1] - 30, 17, HELPER_NOTE, style.MUTED, width=self.size[0] - 56)
        ground.node(self.root).setBin("fixed", self.layer - 1)
        self.arrange()

    def _group(self, ground: Shape, group: str, x: float, y: float) -> float:
        """Draw one heading with its keys, and return where the next one starts."""
        Label(self.root, x, y + 16, 17, group.upper(), style.MUTED, "bold")
        ground.rect(x, y + 32, COLUMN_W, 1, style.FAINT)
        for k, (key, does) in enumerate(self.rows[group]):
            at = y + HEAD_H + (k + 0.5) * ROW_H
            Label(self.root, x, at, 19, key, style.AMBER, width=KEY_W - 16)
            Label(self.root, x + KEY_W, at, 19, does, width=COLUMN_W - KEY_W)
        return y + _height(self.rows[group])


def _height(rows) -> float:
    return HEAD_H + len(rows) * ROW_H + 18


def share_out(rows: dict) -> list[list[str]]:
    """The headings in their order over two columns, cut where the taller one is lowest."""
    names = list(rows)
    cut = min(range(1, len(names) + 1), key=lambda k: max(sum(_height(rows[n]) for n in part) for part in (names[:k], names[k:])))
    return [names[:cut], names[cut:]]
