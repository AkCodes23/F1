"""Choosing the weather during a race. The race goes on behind it, so that the change can be watched."""
from __future__ import annotations

from typing import Callable

import numpy as np

from f1sim.sim.forecast import SKIES, WINDS
from f1sim.sim.weather import Sky

from . import style
from .widgets import Label, Panel, Shape

CELL_W, CELL_H, HEAD_Y, FIRST_Y = 170.0, 42.0, 74.0, 96.0
SIZE = (2 * CELL_W + 3 * style.PAD, FIRST_Y + len(SKIES) * CELL_H + 92)
BELOW_BAR = 84.0         # dp from the top of the window
DAMP_MM, WET_MM = 0.01, 0.1  # water at which a road is called damp and wet


class WeatherMenu(Panel):
    """`choose(part, name)` is called with "sky" or "wind" and the name that was clicked."""

    def __init__(self, choose: Callable[[str, str], None]):
        super().__init__("weather", (1, 0), (-SIZE[0] - style.EDGE, BELOW_BAR), SIZE, 45)
        Shape().rect(0, 0, *SIZE, style.INK_SOLID, style.RADIUS).node(self.root).setBin("fixed", self.layer - 1)
        Label(self.root, style.PAD + 10, 32, 24, "Weather", face="bold")
        self._back = self.root.attachNewNode("chosen")
        self._names: dict[str, Label] = {}
        for column, (part, title, kinds) in enumerate((("sky", "Sky", SKIES), ("wind", "Wind", WINDS))):
            x = style.PAD + column * (CELL_W + style.PAD)
            Label(self.root, x + 10, HEAD_Y, 16, title, style.MUTED)
            for k, name in enumerate(kinds):
                y = FIRST_Y + k * CELL_H
                self._names[name] = Label(self.root, x + 10, y + CELL_H / 2, 19, name, width=CELL_W - 20)
                self.regions[name] = ((x, y + 2, CELL_W, CELL_H - 4), lambda p=part, n=name: choose(p, n))
        line = FIRST_Y + len(SKIES) * CELL_H
        self._now = Label(self.root, style.PAD + 10, line + 28, 17, width=SIZE[0] - 2 * style.PAD - 20)
        self._change = Label(self.root, style.PAD + 10, line + 60, 17, tint=style.MUTED, width=SIZE[0] - 2 * style.PAD - 20)
        self._chosen: set[str] | None = None
        self.visible = False

    def show(self, sky: Sky, picked: dict[str, str], left: float) -> None:
        """`left`: s until the weather is as picked."""
        self._now.set(now_text(sky))
        self._change.set(f"as chosen in {int(left) // 60}:{int(left) % 60:02d}" if left > 0 else
                         "a wet road dries slowly by itself" if sky.water[0].mean() > DAMP_MM and not sky.weather.rain else
                         "changes over 4 minutes")
        chosen = set(picked.values())
        if chosen == self._chosen:
            return
        self._chosen = chosen
        self._back.getChildren().detach()
        for name, (rect, _) in self.regions.items():
            if name in chosen:
                Shape().rect(*rect, style.PAPER, 4).node(self._back)
            self._names[name].set(self._names[name].text, style.DARK_TEXT if name in chosen else style.PAPER)


def now_text(sky: Sky) -> str:
    """The weather of this moment in a line."""
    water, w = float(np.mean(sky.water[0])), sky.weather
    road = "wet" if water >= WET_MM else "damp" if water >= DAMP_MM else "dry"
    return f"Now: rain {w.rain:.1f} mm/h, road {road}, wind {3.6 * w.wind:.0f} km/h"
