"""An arm over every box with a red and a green lamp for the driver, as the teams have them: red while the car has to stay, green when it may go.

Its shape is an ESTIMATE [E] of a typical one. The arm begins over the garage door and ends in front of the car's nose, higher than any person.
"""
from __future__ import annotations

import numpy as np
from ursina import Entity

from f1sim.race.pitlane import BOX_TO_GARAGE_M
from f1sim.track.mesh import MeshData

from . import world_shader as made_of
from .scenery import of, to_entity
from .shapes import at, boxes, merge

AHEAD_M, OVER_M, HIGH_M = 4.6, 0.35, 2.95       # from the middle of the box: the arm, how far it reaches beyond, its height
CASE_M, LOW_M = (0.46, 0.92, 0.22), 2.05        # the case with the lamps, and its lower edge
LAMP_M, LAMPS_UP_M = 0.30, {"red": 0.54, "green": 0.08}     # above the lower edge
STEEL, DARK, DULL = (0.55, 0.57, 0.60), (0.06, 0.06, 0.07), {"red": (0.20, 0.03, 0.03), "green": (0.03, 0.15, 0.06)}
LIT, BRIGHT = {"red": (1.0, 0.07, 0.05), "green": (0.10, 1.0, 0.30)}, 4.0


class PitLights:
    """`area`: a PitArea. One thing for all arms, and two lamps for each box that are hidden while they are off."""

    def __init__(self, area, road):
        n = len(area.box)
        self._level, self._ahead = area.level(road, area.box), area.box_ahead
        self._spot = area.box + AHEAD_M * area.box_ahead
        long = BOX_TO_GARAGE_M + OVER_M
        middle = self._spot + area.box_out * (BOX_TO_GARAGE_M - OVER_M) / 2
        arms = [boxes(at(middle, self._level + HIGH_M), area.box_out, (long, 0.14, 0.14), STEEL),
                boxes(at(self._spot, self._level + LOW_M), self._across(), CASE_M, DARK)]
        self.arms = to_entity(merge(arms + [self._lamp(name, range(n), DULL[name], 0.01) for name in LIT]), name="pit lights")
        self._lamps: dict[tuple[int, str], Entity] = {}
        self._on: dict[int, str] = {}

    def _across(self) -> np.ndarray:
        return np.column_stack([-self._ahead[:, 1], self._ahead[:, 0]])

    def _lamp(self, name: str, which, rgb, out: float) -> MeshData:
        """Seen from the car and from the front."""
        which = list(which)
        return boxes(at(self._spot[which], self._level[which] + LOW_M + LAMPS_UP_M[name]), self._across()[which],
                     (LAMP_M, LAMP_M, CASE_M[2] + 2 * out), rgb)

    def show(self, busy: dict[int, bool]) -> None:
        """`busy`: for every box where a crew is at work whether the car may go. The others are dark."""
        now = {box: "green" if go else "red" for box, go in busy.items()}
        for box in self._on.keys() | now.keys():
            for name in LIT:
                lit = now.get(box) == name
                if lit and (box, name) not in self._lamps:
                    self._lamps[box, name] = of(to_entity(self._lamp(name, [box], LIT[name], 0.02), parent=self.arms), made_of.LAMP, BRIGHT)
                if (box, name) in self._lamps:
                    self._lamps[box, name].visible = lit
        self._on = now
