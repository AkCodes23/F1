"""The one move of a car that defends: who is followed closely may leave the racing line once before a corner, and not while braking.

    moves = Moves(sim, corners); wrong = moves.update(behind)      # once per step; `used`: the move is made

[R] FIA Driving Standards Guidelines for Formula 1, 26 February 2026: one change of direction to defend, and none once the braking has
begun, except to follow the racing line. Coming back to the line is free. How many metres are a move is an estimate [E].
"""
from __future__ import annotations

import numpy as np

CLOSE_S = 1.0               # a car behind within this time is being defended against
MOVE_M, BRAKING_MOVE_M = 1.5, 1.0   # further away from the racing line than before
AGAIN_M = 0.5               # a move is over when the car stays within this of where it went


class Moves:
    def __init__(self, sim, corners):
        self._sim, self._corners, n = sim, corners, sim.n_cars
        self.used = np.zeros(n, dtype=bool)
        self._nearest, self._furthest, self._moving = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        self._stretch, self._spawns = np.full(n, -1), np.full(n, -1)

    def update(self, behind: np.ndarray) -> np.ndarray:
        """`behind`: m to the nearest car behind, inf without one. Returns who made a move in this step that the rules forbid."""
        sim, corners = self._sim, self._corners
        at = corners.at(sim.s)
        away, stretch = np.abs(sim.lateral - corners.line[sim.near]), corners.target[at]
        before_corner = (corners.within[at] < 0) | (corners.to_brake[at] == 0)
        chased = (behind < CLOSE_S * np.maximum(sim.v, 10.0)) & before_corner & ~sim.held
        anew = ~chased | (stretch != self._stretch) | (sim.spawns != self._spawns)
        self.used &= ~anew
        self._moving &= ~anew
        self._nearest = np.where(anew, away, np.minimum(self._nearest, away))
        self._furthest = np.where(anew, away, np.maximum(self._furthest, away))
        self._stretch, self._spawns = stretch, sim.spawns.copy()
        over = self._moving & (away < self._furthest - AGAIN_M)      # it comes back: what follows is another move
        self._moving &= ~over
        self._nearest = np.where(over | self._moving, away, self._nearest)
        braking = corners.to_brake[at] == 0
        new = chased & ~self._moving & (away - self._nearest > np.where(braking, BRAKING_MOVE_M, MOVE_M))
        wrong = new & (self.used | braking)
        self.used |= new
        self._moving |= new
        self._furthest = np.where(new, away, self._furthest)
        return wrong


__all__ = ["Moves"]
