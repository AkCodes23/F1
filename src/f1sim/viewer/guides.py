"""Painted help on the road: the ideal line with its braking points, and what the followed car really did."""
from __future__ import annotations

import numpy as np
from ursina import Entity, Text, color, destroy
from ursina.shaders import unlit_shader

from f1sim.track.guide import braking_starts, compare_braking, first_presses, ideal_guide
from f1sim.track.mesh import MeshData

from .pit_area import pit_area
from .scenery import to_entity

LINE_WIDTH_M, TRAIL_WIDTH_M = 0.12, 0.08
TRAIL_GAP_M = 45.0           # the previous lap's line starts this far ahead of the car
LINE_LIFT_M, TRAIL_LIFT_M, MARK_LIFT_M = 0.05, 0.07, 0.08
PHASE_COLOURS = {1: (0.15, 0.85, 0.30, 0.45), 0: (1.0, 0.80, 0.10, 0.50), -1: (0.95, 0.12, 0.10, 0.65)}
DRIVEN_COLOUR = (0.10, 0.75, 1.0)  # no car and no part of the ideal line has this colour
BAR_DEPTH_M, BAR_HALF_WIDTH_M = 1.2, 2.2
BOARD_GAP_M = 2.2            # from the white line to the board
BOARD_SIZE_M = (2.4, 1.3)
BOARD_HEIGHT_M = 1.2         # lower edge above the road
REFRESH_STEPS = 8            # redraw the driven line every 0.4 s
PAINT_OFFSET = 3             # drawn over the road's own paint


class Guides(Entity):
    """Press L in the viewer to show or hide it.

    Green, yellow and red line: ideal (full throttle, cornering, braking). Blue line and bars:
    where the followed car drove and braked, with the distance to the ideal braking point.
    """

    def __init__(self, telemetry, road, height, car, line=None):
        super().__init__()
        self.telemetry, self.track, self.height, self.tilt = telemetry, road.track, height, np.tan(road.bank)
        self.guide, self._driven, self._count = ideal_guide(road.track, car, road if car.dynamic else None, line), [], 0
        line = self.guide.line
        colours = np.array([PHASE_COLOURS[p] for p in self.guide.phase])
        points = self._lift(line.points, line.station_s, line.offset, LINE_LIFT_M)
        self._paint(_ribbon(np.vstack([points, points[:1]]), LINE_WIDTH_M, np.vstack([colours, colours[:1]])))
        for zone in self.guide.braking:
            self._board(zone)
            self._bar(zone.start_s, float(np.interp(zone.start_s, line.station_s, line.offset)), (1, 1, 1, 0.9))

    def _lift(self, points, stations, offset, by) -> np.ndarray:
        """(x, up, y) just above the road."""
        road, tilt = (np.interp(stations, self.track.s, a, period=self.track.length) for a in (self.height, self.tilt))
        return np.column_stack([points[:, 0], road + offset * tilt + by, points[:, 1]])

    def _paint(self, mesh: MeshData, unlit: bool = True) -> Entity:
        options = {"shader": unlit_shader} if unlit else {}
        entity = to_entity(mesh, PAINT_OFFSET, parent=self, **options)
        entity.setTransparency(True)
        return entity

    def _bar(self, s: float, offset: float, colour) -> Entity:
        """A stripe across the line where braking starts."""
        ends = [self.track.pose_at((s + along) % self.track.length, offset + side) for along, side in (
            (0, BAR_HALF_WIDTH_M), (BAR_DEPTH_M, BAR_HALF_WIDTH_M), (0, -BAR_HALF_WIDTH_M), (BAR_DEPTH_M, -BAR_HALF_WIDTH_M))]
        corners = self._lift(np.array([(x, y) for x, y, _ in ends]), np.full(4, s), offset + BAR_HALF_WIDTH_M * np.array([1, 1, -1, -1]), MARK_LIFT_M)
        return self._paint(MeshData(corners, np.array([[0, 1, 2], [1, 3, 2]]), np.tile(colour, (4, 1))))

    def _board(self, zone) -> None:
        """Sign beside the road with the speed to brake from and down to."""
        pits = pit_area(self.track)
        right, left = self.track.widths_at(zone.start_s)
        for lateral in (left + BOARD_GAP_M, -right - BOARD_GAP_M):
            x, y, heading = self.track.pose_at(zone.start_s, lateral)
            if pits and pits.covers(np.array([[x, y]]), 1.2)[0]:  # a board would stand in the pit lane
                continue
            if self.track.project(x, y).on_track:  # the spot lies on a neighbouring piece of road
                continue
            ground = float(np.interp(zone.start_s, self.track.s, self.height))
            board = Entity(parent=self, position=(x, ground + BOARD_HEIGHT_M + BOARD_SIZE_M[1] / 2, y),
                           rotation_y=90 - np.degrees(heading))
            Entity(parent=board, model="quad", color=color.rgb(0.95, 0.95, 0.95), scale=BOARD_SIZE_M, double_sided=True,
                   shader=unlit_shader)
            Entity(parent=board, model="quad", color=color.rgb(0.85, 0.08, 0.06), scale=(BOARD_SIZE_M[0], 0.45),
                   position=(0, 0.42, -0.02), shader=unlit_shader)
            Text("BRAKE", parent=board, scale=14, origin=(0, 0), position=(0, 0.42, -0.04), color=color.white)
            Text(f"{zone.speed_from * 3.6:.0f} > {zone.speed_to * 3.6:.0f}", parent=board, scale=17, origin=(0, 0),
                 position=(0, -0.22, -0.04), color=color.black)

    def refresh(self, car: int, force: bool = False) -> None:
        """Redraw what car `car` did in the samples telemetry still holds."""
        self._count += 1
        if not self.enabled or (self._count % REFRESH_STEPS and not force):
            return
        for entity in self._driven:
            destroy(entity)
        self._driven = []
        log = self.telemetry.table(car)
        now = log["stint"] == log["stint"][-1] if len(log["stint"]) else []
        if np.count_nonzero(now) < 3:
            return
        x, y, s, offset, brake = (log[name][now] for name in ("x", "y", "distance", "offset", "brake"))
        driven = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
        recent = driven > driven[-1] - self.track.length + TRAIL_GAP_M
        x, y, s, offset, brake = (a[recent] for a in (x, y, s, offset, brake))
        moving = np.flatnonzero(np.append(True, np.hypot(np.diff(x), np.diff(y)) > 0.05))
        if len(moving) < 3:
            return
        path = self._lift(np.column_stack([x, y])[moving], s[moving], offset[moving], TRAIL_LIFT_M)
        self._driven.append(self._paint(_ribbon(path, TRAIL_WIDTH_M, np.tile((*DRIVEN_COLOUR, 0.7), (len(path), 1)))))
        starts = braking_starts(brake, np.arange(len(s))).astype(int)
        for start, first in zip(starts, first_presses(self.guide, s[starts])):
            self._driven.append(self._bar(s[start], offset[start], (*DRIVEN_COLOUR, 0.7)))
            late = compare_braking(self.guide, s[start]) if first else None
            if late is not None:
                self._driven.append(self._note(s[start], offset[start], late))

    def _note(self, s: float, offset: float, late: float) -> Entity:
        x, y, heading = self.track.pose_at(s, offset)
        ground = float(np.interp(s, self.track.s, self.height))
        words = f"{abs(late):.0f} m {'late' if late > 0 else 'early'}" if abs(late) >= 1 else "on the ideal point"
        return Text(words, parent=self, position=(x, ground + 2.4, y), rotation_y=90 - np.degrees(heading), scale=22,
                    origin=(0, 0), color=color.rgb(*DRIVEN_COLOUR), double_sided=True)


def _ribbon(path: np.ndarray, width: float, colours: np.ndarray) -> MeshData:
    """Flat strip along an open path of (x, up, y) points."""
    ahead = np.gradient(path[:, [0, 2]], axis=0)
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    side = np.column_stack([-ahead[:, 1], np.zeros(len(path)), ahead[:, 0]]) * width / 2
    n, i = len(path), np.arange(len(path) - 1)
    triangles = np.vstack([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + 1 + n, i + n])])
    return MeshData(np.vstack([path + side, path - side]), triangles, np.vstack([colours, colours]))
