"""Buttons over the picture: choose a circuit, and play faster or slower."""
from __future__ import annotations

from typing import Callable

from ursina import Button, Entity, Text, camera, color, window

COLUMNS, CELL, GAP = 2, (0.50, 0.052), 0.008
DARK, LIT = color.rgba(0.05, 0.06, 0.08, 0.88), color.rgb(0.16, 0.45, 0.85)
HELP = "M: circuits    , and . : previous and next circuit    - and + : speed"


def _button(text: str, parent, position, scale, on_click: Callable, tint=DARK) -> Button:
    button = Button(text=text, parent=parent, position=position, scale=scale, color=tint, radius=0.15)
    button.highlight_color = LIT.tint(0.1)
    button.text_entity.world_scale = 16
    button.on_click = on_click
    return button


class CircuitMenu(Entity):
    """A grid of circuit names. `choose` is called with the name that was clicked."""

    def __init__(self, titles: dict[str, str], current: str, choose: Callable[[str], None]):
        super().__init__(parent=camera.ui, z=-5, enabled=False)
        rows = -(-len(titles) // COLUMNS)
        width, height = COLUMNS * (CELL[0] + GAP), rows * (CELL[1] + GAP)
        Entity(parent=self, model="quad", color=color.rgba(0.02, 0.03, 0.05, 0.93), scale=(width + 0.06, height + 0.14), z=0.1)
        Text("Choose a circuit", parent=self, origin=(0, 0), position=(0, height / 2 + 0.03), scale=1.3, color=color.white)
        for k, (name, title) in enumerate(titles.items()):
            x = -width / 2 + (k // rows + 0.5) * (CELL[0] + GAP)
            y = height / 2 - (k % rows + 0.5) * (CELL[1] + GAP)
            _button(title, self, (x, y), CELL, lambda n=name: choose(n), LIT if name == current else DARK)


class ControlBar(Entity):
    """Circuit and speed buttons at the bottom of the window."""

    def __init__(self, menu: Callable, slower: Callable, faster: Callable):
        super().__init__(parent=camera.ui, position=(0, window.bottom[1] + 0.095), z=-1)
        _button("Circuits", self, (-0.17, 0), (0.17, 0.042), menu)
        _button("-", self, (-0.045, 0), (0.05, 0.042), slower)
        Entity(parent=self, model="quad", color=DARK, position=(0.075, 0, 0.1), scale=(0.17, 0.042))
        self.speed = Text("1x", parent=self, origin=(0, 0), position=(0.075, 0), scale=0.9, color=color.white)
        _button("+", self, (0.195, 0), (0.05, 0.042), faster)

    def show(self, rate: float, reached: float) -> None:
        behind = rate > 1 and reached < 0.85 * rate
        self.speed.text = f"{rate:g}x" + (f" (reaching {reached:.1f}x)" if behind else "")
