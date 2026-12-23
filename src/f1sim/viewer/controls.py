"""Buttons, menus and messages over the picture."""
from __future__ import annotations

from typing import Callable

from . import style
from .cameras import CHASE, HELICOPTER, ONBOARD, TRACKSIDE
from .start_lights import COLUMNS
from .widgets import Label, Panel, Shape, screen_width

BAR_H, GROUP_GAP, TOP_LAYER = 40.0, 8.0, 40
MENU_COLUMNS, CELL_W, CELL_H = 3, 330.0, 44.0
BANNER_H, BANNER_Y = 46.0, 92.0
NOTICE_GAP = 12.0        # between a line in the middle and what stands on its left
START_LAMP_R, START_LAMP_STEP, START_H, START_TEXT_H = 18.0, 50.0, 62.0, 34.0
START_ASIDE = 255.0       # dp from the middle: the lamps on the gantry are left of it, from every place on every grid (test_start_lights.py)
LAMP_OFF, LAMP_ON = (0.17, 0.05, 0.05, 1.0), (1.0, 0.09, 0.06, 1.0)
BANNERS = {"flag": (style.AMBER, style.DARK_TEXT), "green": (style.GREEN, style.DARK_TEXT), "penalty": (style.RED, style.PAPER)}


class Toolbar(Panel):
    """One line of buttons at the top right. `actions`: what each button name does."""

    def __init__(self, actions: dict[str, Callable]):
        groups = [[(ONBOARD, 96), (CHASE, 76), (TRACKSIDE, 100), (HELICOPTER, 108)], [("-", 38), ("rate", 78), ("+", 38)],
                  [("Telemetry", 108)], [("Keys", 64)]]
        groups = [[(name, w)] for name, w in (("Box", 72), ("Drive", 72), ("Weather", 96), ("Season", 84), ("Circuits", 96)) if name in actions] + groups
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


class StartSignal(Panel):
    """The five lights of a start, large enough to see from the back of the grid, and what is said after they went out. It
    hangs beside the gantry, never over it."""

    def __init__(self):
        width = COLUMNS * START_LAMP_STEP + 2 * style.PAD
        super().__init__("start signal", (0.5, 0), (START_ASIDE, BANNER_Y), (width, START_H), TOP_LAYER - 9)
        self._shown: tuple[int, str] | None = None
        self.visible = False

    def show(self, now: tuple[int, str] | None) -> None:
        """What start_lights.signal() says."""
        if now == self._shown:
            return
        self._shown, self.visible = now, now is not None
        self.root.getChildren().detach()
        if now is None:
            return
        lit, text = now
        width, high = self.size[0], START_H + (START_TEXT_H if text else 0.0)
        shape = Shape().rect(0, 0, width, high, style.INK_SOLID, style.RADIUS)
        for k in range(COLUMNS):
            x = style.PAD + (k + 0.5) * START_LAMP_STEP
            shape.disc(x, START_H / 2, START_LAMP_R + 3, (0.0, 0.0, 0.0, 1.0), 40)
            shape.disc(x, START_H / 2, START_LAMP_R, LAMP_ON if k < lit else LAMP_OFF, 40)
        shape.node(self.root).setBin("fixed", self.layer - 1)
        if text:
            Label(self.root, width / 2, START_H + START_TEXT_H / 2 - 7, 20, text, face="bold", align="center", width=width - 2 * style.PAD)


class Notice(Panel):
    """A short line in the middle of the picture, such as the driving keys or that a circuit is loading."""

    def __init__(self, name: str, down: float, size: float = 22):
        self._text, self._type, self._wide, self._from = "", size, 0.0, 0.0
        super().__init__(name, (0.5, down), (0, 0), (0, 0), TOP_LAYER + 10)
        self.visible = False

    def keep_right_of(self, x: float) -> None:
        """Stay in the middle, or as far to the right of it as leaves what ends at `x` in sight."""
        if x != self._from:
            self._from = x
            self.arrange()

    def arrange(self) -> None:
        half, wide = self._wide / 2, screen_width()
        self.offset = (max(0.0, min(self._from + NOTICE_GAP + half, wide - style.EDGE - half) - wide / 2), 0.0)
        super().arrange()

    def show(self, text: str) -> None:
        if text == self._text:
            return
        self._text, self.visible = text, bool(text)
        self.root.getChildren().detach()
        if text:
            label = Label(self.root, 0, 0, self._type, text, align="center", width=1100)
            w, h = label.drawn_width + 48, self._type * 2.2
            self._wide = w
            self.arrange()
            Shape().rect(-w / 2, -h / 2, w, h, style.INK_SOLID, style.RADIUS).node(self.root).setBin("fixed", self.layer - 1)
