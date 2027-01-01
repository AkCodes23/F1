"""Who is to blame for a contact, after the FIA's Driving Standards Guidelines for Formula 1 of 26 February 2026 [R].

    blame = Blame(track, line, car, corners); share = blame.of(me, other, ...)     1: me, 0: the other one, 0.5: a racing incident

What the guidelines say, as far as it can be read off two cars at the moment they touch:
  A    on the inside of a corner a car must be given room if its front axle is at least beside the mirror of the other one, and if
       it did not dive in
  B    on the outside only if its front axle is ahead of that of the other one
  G    nobody may crowd another car on a straight
  H    who defends may not change direction under braking, except to follow the racing line
and who hits a car from behind is to blame, unless that one moved across its nose. The guidelines judge the apex and the whole story;
this judges the moment of the contact, so a few cases will come out differently than with real stewards [E].
"""
from __future__ import annotations

import numpy as np

AXLE_TO_MIRROR_M = 1.6      # the mirror stands so far behind the front axle [E]
TAIL_SHARE = 0.75           # of a car's length between two cars, from which one is behind the other and not beside it [E]
LEVEL_M = 0.3               # front axles nearer than this are level
DIVE_MPS = 6.0              # so much faster than the other car in a corner: dived in [E]
ACROSS_MPS, ACROSS_M = 1.0, 1.0     # sideways speed of a car that moves across, and how far beside the one behind it still was [E]
EVEN_MPS = 0.3              # sideways speeds that differ by less: both moved together
BEND_M = (-20.0, 80.0)      # where the direction of a corner is read, from the car
BEND = 0.004                # 1/m: a corner, where no list of corners says so
SHARED = 0.5


class Blame:
    def __init__(self, track, line: np.ndarray, car, corners=None):
        """`line`: m left of the middle, at each station, of the racing line. `corners`: of awareness.py, which knows the braking zones."""
        self._s, self._line, self._length, self._car, self._corners = track.s, line, track.length, car, corners
        ahead = np.arange(*BEND_M, 5.0)
        near = np.searchsorted(track.s, (track.s[:, None] + ahead) % track.length, side="right") - 1
        bends = np.asarray(track.curvature)[near]
        most = bends[np.arange(len(bends)), np.abs(bends).argmax(axis=1)]
        self._inside = np.sign(most)                # 1: the inside is on the left
        self._corner = np.abs(most) > BEND

    def of(self, ahead: np.ndarray, s: np.ndarray, lateral: np.ndarray, before: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
        """Share of the blame of the first car of each pair. `ahead`: (pairs,) m by which the second one is further along the road;
        the others (pairs, 2): place along the road and beside its middle, `before`: the latter a step of `dt` ago, and speed."""
        rows = np.arange(len(ahead))
        back = np.where(ahead >= 0, 0, 1)           # which of the two is behind
        gap = np.abs(ahead)
        behind, front = (rows, back), (rows, 1 - back)
        side = np.sign(lateral[front] - lateral[behind])            # 1: the front one is on the left of the other
        apart = np.abs(lateral[front] - lateral[behind])
        speed = (lateral - before) / dt
        its, mine = -side * speed[front], side * speed[behind]      # how fast each moves towards the other
        here = (np.searchsorted(self._s, s[front] % self._length, side="right") - 1) % len(self._s)
        corner = self._corner[here] if self._corners is None else self._corners.within[self._corners.at(s[front] % self._length)] >= 0
        faster = v[behind] - v[front]

        was = self._line[(np.searchsorted(self._s, (s[front] - v[front] * dt) % self._length, side="right") - 1) % len(self._s)]
        from_line = np.abs(lateral[front] - self._line[here]) > np.abs(before[front] - was)
        across = (its > ACROSS_MPS) & (its > mine) & (apart > ACROSS_M) & (~corner | from_line)
        tail = np.where(across, 0.0, 1.0)

        sideways = np.where(np.abs(mine - its) < EVEN_MPS, SHARED, (mine > its) * 1.0)
        inside = side == -self._inside[here]                        # the one behind is on the inside
        room = np.where(inside, gap <= AXLE_TO_MIRROR_M, gap <= LEVEL_M)
        turn = np.where(room, sideways, 1.0)
        turn = np.where(inside & (faster > DIVE_MPS), 1.0, turn)
        turn = np.where(~inside & (-faster > DIVE_MPS) & (its > ACROSS_MPS), 0.0, turn)     # dived in, got ahead and slid into the other

        of_behind = np.where(gap > TAIL_SHARE * self._car.length, tail, np.where(corner, turn, sideways))
        return np.where(back == 0, of_behind, 1 - of_behind)
