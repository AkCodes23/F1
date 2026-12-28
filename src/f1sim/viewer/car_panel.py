"""The car from above at the right, with a light for every part that can break: green while it is whole, amber once it is damaged, red
when it is as good as lost. The worst faults stand below it in words, the tyre that is flat by its place on the car.

`faults` is plain arithmetic; `CarPanel` draws it. It reads the race and changes nothing.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.trouble import Trouble
from f1sim.sim.damage import MODES
from f1sim.sim.telemetry import CORNERS

from . import style
from .widgets import Label, Panel, Shape

WIDTH, TOP = 250.0, 88.0
HEAD_H, CAR_H, LINE_H, LINES, FOOT = 34.0, 214.0, 22.0, 4, 10.0
HEIGHT = HEAD_H + CAR_H + LINES * LINE_H + FOOT
MIDDLE = WIDTH / 2
FROM, LOST = 0.03, 0.5        # share broken from which a light is amber, and red [E]
WHOLE, BODY = (0.13, 0.50, 0.31, 1.0), (0.25, 0.27, 0.33, 1.0)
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


def _box(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _both(points):
    """The same on the other side of the car."""
    return [(-x, y) for x, y in reversed(points)]


_ARM = [(12, 0), (44, -7), (44, -3), (12, 5)], [(12, 12), (44, 9), (44, 13), (12, 17)]
# Outlines in dp from the front of the car's middle line, in the order in which they are drawn. A side is as the driver sees it.
PARTS: tuple[tuple[str, list], ...] = (
    ("wing_left", [(-46, 13), (-44, 2), (-2, 0), (-2, 12)]), ("wing_right", _both([(-46, 13), (-44, 2), (-2, 0), (-2, 12)])),
    *((f"arm_{corner}", _both([(x, y + at) for x, y in piece]) if corner[1] == "l" else [(x, y + at) for x, y in piece])
      for corner, at in (("fl", 38), ("fr", 38), ("rl", 160), ("rr", 160)) for piece in _ARM),
    ("floor", [(-16, 84), (16, 84), (40, 100), (40, 150), (26, 172), (-26, 172), (-40, 150), (-40, 100)]),
    ("floor", _box(-40, 192, 80, 11)),
    ("body", [(-5, 10), (5, 10), (13, 62), (15, 96), (-15, 96), (-13, 62)]),
    ("engine", [(-13, 104), (13, 104), (10, 146), (-10, 146)]), ("gearbox", _box(-7, 150, 14, 36)),
    ("tyre_fl", _box(-62, 26, 18, 38)), ("tyre_fr", _box(44, 26, 18, 38)), ("tyre_rl", _box(-64, 146, 21, 41)), ("tyre_rr", _box(43, 146, 21, 41)),
)
BRAKE_DOTS = ((-40, 45), (40, 45), (-39, 166), (39, 166))


class CarPanel(Panel):
    def __init__(self):
        super().__init__("car", (1, 0), (-WIDTH - style.EDGE, TOP), (WIDTH, HEIGHT))
        Shape().rect(0, 0, *self.size, style.INK, style.RADIUS).node(self.root).setBin("fixed", self.layer - 1)
        Label(self.root, style.PAD, 19, 15, "CAR DAMAGE", style.MUTED)
        self.car, self._shown = self.root.attachNewNode("parts"), None
        self.lines = [Label(self.root, MIDDLE, HEAD_H + CAR_H + (k + 0.5) * LINE_H, 17, "", face="bold", align="center", width=WIDTH - 2 * style.PAD)
                      for k in range(LINES)]
        self.lights: dict[str, tuple] = {}

    def show(self, found: list[Fault]) -> None:
        look = tuple((fault.part, light(fault.broken), fault.words) for fault in found)
        if look == self._shown:
            return
        self._shown = look
        broken: dict[str, float] = {}
        for fault in found:
            broken[fault.part] = max(broken.get(fault.part, 0.0), fault.broken)
        self.lights = {part: light(broken.get(part, 0.0)) for part, _ in PARTS if part != "body"} | {"brakes": light(broken.get("brakes", 0.0))}
        self.car.getChildren().detach()
        shape, at = Shape(), np.array([MIDDLE, HEAD_H + 4])
        for part, outline in PARTS:
            shape.polygon(np.array(outline, dtype=float) + at, self.lights.get(part, BODY))
        for spot in BRAKE_DOTS:
            shape.disc(*(at + spot), 4, self.lights["brakes"], 16)
        shape.disc(*(at + (0, 78)), 7, style.INK_SOLID)
        shape.node(self.car)
        for fault in found:
            if fault.part.startswith("tyre_"):
                corners = np.array(dict(PARTS)[fault.part], dtype=float) + at
                Label(self.car, *(corners.mean(axis=0) + (-34 if fault.part[-1] == "l" else 34, 0)), 15, "FLAT", style.RED, "bold", "center")
        words = [(fault.words, light(fault.broken)) for fault in found] or [("No damage", style.GREEN)]
        if len(words) > LINES:
            words[LINES - 1:] = [(f"and {len(words) - LINES + 1} more", style.AMBER)]
        for k, line in enumerate(self.lines):
            line.set(*(words[k] if k < len(words) else ("", style.PAPER)))
