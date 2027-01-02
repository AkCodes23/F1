"""The world in a mirror: every circuit is also its own mirror image, with left and right changed over.

A car is as good at turning left as at turning right, so what was driven on one circuit is as true on its mirror image. Nothing has to be
simulated for it: the numbers that a driver sees and does are changed over. Twelve circuits become twenty-four.

    turn = Mirror(car, extras); turn.seen(obs); turn.done(actions)      both are their own opposites
"""
from __future__ import annotations

import numpy as np

from f1sim.race.awareness import GROUPS
from f1sim.race.cockpit import SEEN, action_size, known
from f1sim.race.neighbours import FEATURES
from f1sim.race.sights import EXTRA, NEAREST, OWN
from f1sim.sim.batch import CREST_AHEAD_M, DYNAMIC_OBS, LOOK_AHEAD_M, OBS_SIZE, RAY_ANGLES, SLOPE_AHEAD_M


def landmarks(extras=()) -> np.ndarray:
    """The places of the banking, slopes, crests and kerbs among the numbers that a driver sees."""
    hills = OBS_SIZE + 7 + np.arange(1 + len(SLOPE_AHEAD_M) + len(CREST_AHEAD_M))
    if "aware" not in extras:
        return hills
    names = [name for name, _ in GROUPS]
    first = Mirror.before_aware(extras) + sum(n for _, n in GROUPS[:names.index("kerbs")])
    return np.append(hills, first + np.arange(4))


class _Row:
    """Numbers in the order in which they stand: where each one comes from in the mirror, and with which sign."""

    def __init__(self):
        self.order, self.sign = [], []

    def same(self, n: int = 1) -> None:
        self._add(range(n), 1.0)

    def turned(self, n: int = 1) -> None:
        self._add(range(n), -1.0)

    def swapped(self, n: int = 2) -> None:
        """The first one is the last one's counterpart on the other side, and so on."""
        self._add(range(n - 1, -1, -1), 1.0)

    def _add(self, order, sign: float) -> None:
        begin = len(self.order)
        self.order += [begin + k for k in order]
        self.sign += [sign] * len(order)


def _road(row: _Row) -> None:
    """BatchSim.observe"""
    row.same(); row.turned(); row.same(2); row.turned(); row.same(); row.swapped()     # speed, wheel, load, pedal, sine, cosine, edges
    row.swapped(len(RAY_ANGLES))
    row.turned(len(LOOK_AHEAD_M) - 1)
    assert len(row.order) == OBS_SIZE


def _motion(row: _Row) -> None:
    """_sense_motion and _sense_road"""
    row.turned(4); row.same(); row.turned(); row.same()       # slide, turning, slip in front and behind, braking, side force, flap
    row.turned(); row.same(len(SLOPE_AHEAD_M) + len(CREST_AHEAD_M))


def _others(row: _Row) -> None:
    """sights.look"""
    for _ in range(2 * NEAREST):
        row.same(); row.turned(); row.same(); row.turned(); row.same()
    assert FEATURES == 5
    row.same(2 + OWN)


def _aware(row: _Row) -> None:
    """awareness.py"""
    for name, n in GROUPS:
        if name == "cars around":
            row.turned(2 * NEAREST); row.same(n - 2 * NEAREST)      # how they stand against me
        elif name == "kerbs":
            row.swapped(); row.swapped()
        elif name == "damage":
            row.same(2); row.turned(); row.same(); row.turned(); row.same(2)    # the side that is broken, the flat tyre
        else:
            row.same(n)


class Mirror:
    @staticmethod
    def before_aware(extras) -> int:
        """How many numbers stand before those of awareness.py."""
        return OBS_SIZE + DYNAMIC_OBS + EXTRA + sum(SEEN[name] for name in known(extras) if name != "aware")

    def __init__(self, car, extras=()):
        if not car.dynamic:
            raise ValueError("only the dynamic car is known here")
        row, extras = _Row(), known(extras)
        _road(row), _motion(row), _others(row)
        if "weather" in extras:
            row.same(3); row.turned()           # wind from the side
        for name in ("controls", "flags"):
            if name in extras:
                row.same(SEEN[name])
        if "aware" in extras:
            _aware(row)
        self.order, self.sign = np.array(row.order), np.array(row.sign, dtype=np.float32)
        self.size = len(self.order)
        self.turned = np.ones(action_size(extras), dtype=np.float32)
        self.turned[0] = -1.0

    def seen(self, obs: np.ndarray) -> np.ndarray:
        return obs[..., self.order] * self.sign

    def done(self, actions: np.ndarray) -> np.ndarray:
        return actions * self.turned
