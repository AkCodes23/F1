"""The car from above at the right, with a light for every part that can break: green while it is whole, amber once it is damaged, red
when it is as good as lost. The worst faults stand below it in words, the tyre that is flat by its place on the car.

`faults` is plain arithmetic; `CarPanel` shows it, with the drawing of car_picture.py. It reads the race and changes nothing.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from panda3d.core import CardMaker, TransparencyAttrib
from ursina import Texture

from f1sim.race.trouble import Trouble
from f1sim.sim.damage import MODES
from f1sim.sim.telemetry import CORNERS

from . import style
from .car_picture import PARTS, car_picture, tyre_at
from .widgets import Label, Panel, Shape

WIDTH, TOP = 250.0, 88.0
HEAD_H, CAR_H, LINE_H, LINES, FOOT = 34.0, 250.0, 23.0, 4, 10.0
HEIGHT = HEAD_H + CAR_H + LINES * LINE_H + FOOT
MIDDLE = WIDTH / 2
FROM, LOST = 0.03, 0.5        # share broken from which a light is amber, and red [E]
WHOLE = (0.15, 0.60, 0.37, 1.0)
SYSTEMS = {"engine": "Engine", "gearbox": "Gearbox", "brakes": "Brakes", "hydraulics": "Hydraulics"}


class Fault(NamedTuple):
    part: str        # as in PARTS
    broken: float    # 0 .. 1
    words: str


def faults(trouble: Trouble, c: int) -> list[Fault]:
    """What is wrong with car `c`, the worst first; flat tyres before everything else."""
    damage = trouble.damage
    if damage is None:
        return []
    found = [Fault(f"tyre_{corner}", 1.0, f"{name.capitalize()} tyre flat") for corner, name, flat in
             zip(CORNERS, CORNERS.values(), trouble.flat_wheels[c]) if flat]
    rest = [Fault(name, 1.0, f"{SYSTEMS[name]} failed") for name, failed in zip(MODES, damage.failed[c]) if failed]
    for way, side in ((1, "left"), (-1, "right")):       # `nose_side`: how much more is broken on the left, over two
        rest.append(_worn(f"wing_{side}", damage.nose[c] + way * damage.nose_side[c], f"Front wing {side}"))
    rest.append(_worn("floor", damage.floor[c], "Floor and rear wing"))
    rest += [_worn(f"arm_{corner}", 1 - left, f"{name.capitalize()} suspension") for (corner, name), left in zip(CORNERS.items(), damage.suspension[c])]
    return found + sorted((fault for fault in rest if fault.broken >= FROM), key=lambda fault: -fault.broken)


def _worn(part: str, broken: float, name: str) -> Fault:
    broken = float(np.clip(broken, 0, 1))
    return Fault(part, broken, f"{name} {100 * broken:.0f}%")


def light(broken: float) -> tuple:
    return WHOLE if broken < FROM else style.AMBER if broken < LOST else style.RED


class CarPanel(Panel):
    def __init__(self):
        super().__init__("car", (1, 0), (-WIDTH - style.EDGE, TOP), (WIDTH, HEIGHT))
        Shape().rect(0, 0, *self.size, style.INK, style.RADIUS).node(self.root).setBin("fixed", self.layer - 1)
        Label(self.root, style.PAD, 19, 15, "CAR DAMAGE", style.MUTED)
        card = CardMaker("car")
        card.setFrame(0, WIDTH, -HEAD_H - CAR_H, -HEAD_H)
        self.car = self.root.attachNewNode(card.generate())
        self.car.setTransparency(TransparencyAttrib.MAlpha)
        self.flat = self.root.attachNewNode("flat")
        self.lines = [Label(self.root, MIDDLE, HEAD_H + CAR_H + (k + 0.5) * LINE_H, 17, "", face="bold", align="center", width=WIDTH - 2 * style.PAD)
                      for k in range(LINES)]
        self.lights: dict[str, tuple] = {}
        self._shown = None

    def show(self, found: list[Fault]) -> None:
        look = tuple((fault.part, light(fault.broken), fault.words) for fault in found)
        if look == self._shown:
            return
        self._shown = look
        broken: dict[str, float] = {}
        for fault in found:
            broken[fault.part] = max(broken.get(fault.part, 0.0), fault.broken)
        lights = {part: light(broken.get(part, 0.0)) for part in PARTS}
        if lights != self.lights:
            self.lights = lights
            self._draw_car()
        words = [(fault.words, light(fault.broken)) for fault in found] or [("No damage", style.GREEN)]
        if len(words) > LINES:
            words[LINES - 1:] = [(f"and {len(words) - LINES + 1} more", style.AMBER)]
        for k, line in enumerate(self.lines):
            line.set(*(words[k] if k < len(words) else ("", style.PAPER)))

    def _draw_car(self) -> None:
        self.car.setTexture(Texture(car_picture(self.lights, (WIDTH, CAR_H), WHOLE), filtering="mipmap")._texture, 1)
        self.flat.getChildren().detach()
        for corner in CORNERS:
            if self.lights[f"tyre_{corner}"] == style.RED:
                x, y = tyre_at(corner)
                Label(self.flat, MIDDLE + x + (-40 if x < 0 else 40), HEAD_H + CAR_H / 2 + y, 15, "FLAT", style.RED, "bold", "center")
