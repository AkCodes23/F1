"""Buttons, menus and messages over the picture."""
from __future__ import annotations

from typing import Callable

from . import style
from .cameras import CHASE, HELICOPTER, ONBOARD, TRACKSIDE
from .widgets import Label, Panel, Shape

BAR_H, GROUP_GAP, TOP_LAYER = 40.0, 8.0, 40
MENU_COLUMNS, CELL_W, CELL_H = 3, 330.0, 44.0
KEY_W, KEY_ROW_H, HELP_W = 190.0, 32.0, 620.0
BANNER_H, BANNER_Y = 46.0, 92.0
BANNERS = {"flag": (style.AMBER, style.DARK_TEXT), "green": (style.GREEN, style.DARK_TEXT), "penalty": (style.RED, style.PAPER)}
VIEW_KEYS = (("Click a car or its row", "see it from on board"), ("Click the lap counter", "other columns on the timing board"), ("C", "on board, chase, television or helicopter view"), ("Tab", "next car"),
             ("T", "telemetry"), ("P or 1 to 0", "telemetry page"), ("L", "racing line and braking points"),
             ("- and +", "playback speed"), ("Q", "picture quality: low, medium or high"), ("M", "circuits"), (", and .", "previous and next circuit"),
             ("Amber dot", "the rule-based helper drives for this AI now"), ("R", "start again, or the next race"), ("H", "this list"), ("Esc", "close, or quit"))
DRIVE_KEYS = (("W or Up", "throttle"), ("S, Down or Space", "brake"), ("A D or Left Right", "steer"))
BOX_KEYS = (("B", "call for new tyres"), ("E", "battery: last the race, full power or recharge"))
TAKE_KEYS = (("G", "drive the car you follow, or give it back"), ("V", "choose the weather"), ("K", "see the last pit stop again, then earlier ones"))
PAD_KEYS = (("Gamepad", "left stick steers, triggers drive and brake"),)


class Toolbar(Panel):
    """One line of buttons at the top right. `actions`: what each button name does."""

    def __init__(self, actions: dict[str, Callable]):
        groups = [[("Circuits", 96)], [(ONBOARD, 96), (CHASE, 76), (TRACKSIDE, 100), (HELICOPTER, 108)], [("-", 38), ("rate", 78), ("+", 38)],
                  [("Telemetry", 108)], [("Keys", 64)]]
        groups = [[(name, w)] for name, w in (("Box", 72), ("Drive", 72), ("Weather", 96)) if name in actions] + groups
        width = sum(w for group in groups for _, w in group) + GROUP_GAP * (len(groups) - 1)
        super().__init__("toolbar", (1, 0), (-width - style.EDGE, style.EDGE), (width, BAR_H))
        ground, x = Shape(), 0.0
        self._back = self.root.attachNewNode("chosen")
        self.labels: dict[str, Label] = {}
        for group in groups:
            ground.rect(x, 0, sum(w for _, w in group), BAR_H, style.INK, style.RADIUS)
            for name, w in group:
                self.labels[name] = Label(self.root, x + w / 2, BAR_H / 2, 18, name.capitalize(), align="center", width=w - 10)
                if name in actions:
                    self.regions[name] = ((x + 3, 3, w - 6, BAR_H - 6), actions[name])
                x += w
            x += GROUP_GAP
        ground.node(self.root).setBin("fixed", self.layer - 1)
        self._chosen: set[str] | None = None

    def show(self, chosen: set[str], rate: float, reached: float) -> None:
        behind = rate > 1 and reached < 0.85 * rate
        self.labels["rate"].set(f"{reached:.1f} of {rate:g}x" if behind else f"{rate:g}x")
        if chosen == self._chosen:
            return
        self._chosen = set(chosen)
        self._back.getChildren().detach()
        shape = Shape()
        for name, (rect, _) in self.regions.items():
            if name in chosen:
                shape.rect(*rect, style.PAPER, 4)
            self.labels[name].set(self.labels[name].text, style.DARK_TEXT if name in chosen else style.PAPER)
        if chosen & self.regions.keys():
            shape.node(self._back)


class CircuitMenu(Panel):
    """A grid of circuit names. `choose` is called with the name that was clicked."""

    def __init__(self, titles: dict[str, str], current: str, choose: Callable[[str], None]):
        rows = -(-len(titles) // MENU_COLUMNS)
        size = (MENU_COLUMNS * CELL_W + 2 * style.PAD, rows * CELL_H + 84)
        super().__init__("circuits", (0.5, 0.5), (-size[0] / 2, -size[1] / 2), size, TOP_LAYER)
        shape = Shape().rect(0, 0, *size, style.INK_SOLID, style.RADIUS)
        Label(self.root, style.PAD + 12, 36, 26, "Choose a circuit", face="bold")
        for k, (name, title) in enumerate(titles.items()):
            x, y = style.PAD + k // rows * CELL_W, 68 + k % rows * CELL_H
            if name == current:
                shape.rect(x, y + 2, CELL_W - 6, CELL_H - 4, style.PAPER, 4)
            Label(self.root, x + 12, y + CELL_H / 2, 19, title, style.DARK_TEXT if name == current else style.PAPER, width=CELL_W - 30)
            self.regions[name] = ((x, y + 2, CELL_W - 6, CELL_H - 4), lambda n=name: choose(n))
        shape.node(self.root).setBin("fixed", self.layer - 1)
        self.visible = False

    enabled = Panel.visible


class Help(Panel):
    def __init__(self, drives: bool, can_box: bool, can_take: bool = False):
        keys = ((*DRIVE_KEYS, *(BOX_KEYS if can_box else ()), *PAD_KEYS) if drives else ()) + (TAKE_KEYS if can_take else ()) + VIEW_KEYS
        size = (HELP_W, len(keys) * KEY_ROW_H + 92)
        super().__init__("help", (0.5, 0.5), (-size[0] / 2, -size[1] / 2), size, TOP_LAYER)
        Shape().rect(0, 0, *size, style.INK_SOLID, style.RADIUS).node(self.root)
        Label(self.root, 28, 38, 26, "Keys", face="bold")
        for k, (key, does) in enumerate(keys):
            y = 84 + k * KEY_ROW_H
            Label(self.root, 28, y, 18, key, style.AMBER, width=KEY_W)
            Label(self.root, 28 + KEY_W + 20, y, 18, does, width=HELP_W - KEY_W - 70)
        self.visible = False


class Banner(Panel):
    """What race control says. Hidden while it says nothing."""

    def __init__(self):
        super().__init__("banner", (0.5, 0), (0, BANNER_Y), (0, BANNER_H), TOP_LAYER - 10)
        self._said = ("", "")
        self.visible = False

    def show(self, kind: str, text: str) -> None:
        if (kind, text) == self._said:
            return
        self._said = (kind, text)
        self.visible = bool(text)
        self.root.getChildren().detach()
        if not text:
            return
        ground, ink = BANNERS[kind]
        label = Label(self.root, 0, BANNER_H / 2, 22, text, ink, "bold", "center", width=780)
        width = label.drawn_width + 56
        Shape().rect(-width / 2, 0, width, BANNER_H, ground, 4).node(self.root).setBin("fixed", self.layer - 1)


class Notice(Panel):
    """A short line in the middle of the picture, such as the driving keys or that a circuit is loading."""

    def __init__(self, name: str, down: float, size: float = 22):
        super().__init__(name, (0.5, down), (0, 0), (0, 0), TOP_LAYER + 10)
        self._text, self._type = "", size
        self.visible = False

    def show(self, text: str) -> None:
        if text == self._text:
            return
        self._text, self.visible = text, bool(text)
        self.root.getChildren().detach()
        if text:
            label = Label(self.root, 0, 0, self._type, text, align="center", width=1100)
            w, h = label.drawn_width + 48, self._type * 2.2
            Shape().rect(-w / 2, -h / 2, w, h, style.INK_SOLID, style.RADIUS).node(self.root).setBin("fixed", self.layer - 1)
