"""Flat spots: BatchSim(..., effects=[..., Wheels(), RunOff(), FlatSpots(), Ride()]).

A wheel that stands still while the car moves grinds one patch of its tyre flat. That costs grip and shakes the car until
the tyres are changed.

Drivers here brake with a full pedal at every corner, so a full pedal alone means nothing. A wheel locks only if, with the
pedal past BRAKING,
  * the car slides or spins: its nose points more than `slide_from` away from where it goes; or
  * the tyres hold far less than they should: cold tyres, water, gravel, grass. `grip_from` is compared with the grip that all
    effects before this one have left, so give it after them. It needs no model of the wheel's own speed.
With `FlatSpotParams(brake_locks=True)`, opt-in, a wheel also locks when its brake asks for more than the tyre can hold under
its load in that corner (sim/brake_use.py), and a locked tyre holds less than one at its peak. For drivers who modulate the
pedal: race/pedal_feel.py gives the rule drivers a foot that errs. `aided` spares the cars that brake with a full pedal at every
corner, as trained models and a keyboard do: an aid releases their brakes in time, as the compiled step always did.
How flat it gets follows from the energy rubbed into the patch [P]: friction, load and speed. A wet road carries much of the load
on water and loose ground gives way, so a wheel that locks there suffers little, which is why few spots come from rain alone.

The shake has the frequency of the wheel, up to 45 Hz, which a control step of 50 ms cannot carry. So the car feels it as
grip lost, and `shake` gives its size for a picture, a sound or a driver. Left out: suspension broken by the shaking, a
wheel that always stops at the same patch again, and heat.

[P] physics, [E] estimate. Nothing about sizes is published. [M] measured here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from .brake_use import brake_use, build_of
from .dynamics import COND, FORCE
from .effects import Effect
from .telemetry import CORNERS, Channel
from .wheels import Wheels

BRAKING = 0.5            # pedal from which a wheel can lock [E]
SLOWEST = 5.0            # m/s; below it nothing is worn
NEW_SPOT = 0.05          # flatness from which a wheel counts as spotted [E]
GRIP_FRONT, GRIP_REAR = COND["grip_front"], COND["grip_rear"]
LOAD_FRONT, LOAD_REAR = FORCE["load_front"], FORCE["load_rear"]


@dataclass(frozen=True)
class FlatSpotParams:
    slide_from: float = 12.0       # degrees between nose and path at which braked wheels start to lock [E]
    slide_full: float = 30.0       # and at which all of them stand still [E]
    # Share of the fitted grip below which a full pedal starts to lock a wheel [E]. Braking in races leaves 0.85 and more on
    # a dry road, 0.59 and more on the right tyres in rain [M].
    grip_from: float = 0.52
    grip_full: float = 0.30        # and at which it stands still [E]
    friction: float = 1.3          # of a locked tyre on a dry road [E]
    energy: float = 5.0e5          # J rubbed into one tyre that make the worst spot: 1 s locked at 70 m/s is about 4.5e5 [E]
    wet_share: float = 0.2         # of that wear is left on a soaked road [E]
    grip_loss: float = 0.04        # of an axle with both tyres at their worst [E]
    shake_g: float = 1.5           # g at the axle, worst spot, at 70 m/s [E]
    brake_locks: bool = False      # a pedal beyond what the tyre can hold locks its wheel
    use_full: float = 1.15         # times what the tyre can hold at which its wheel stands still; it starts at 1 [E]
    locked_grip: float = 0.15      # share of an axle's grip lost while both its wheels stand still [E]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{f.name} must be a number of at least zero, got {value}")
        if self.slide_full <= self.slide_from or self.grip_full >= self.grip_from or self.energy == 0:
            raise ValueError("slide_full must be above slide_from, grip_full below grip_from, and energy above zero")
        if self.grip_loss >= 1 or self.locked_grip >= 1 or self.wet_share > 1:
            raise ValueError("grip_loss and locked_grip must be below 1 and wet_share at most 1")
        if self.use_full <= 1:
            raise ValueError("use_full must be above 1, where a wheel starts to lock")


@njit(cache=True)
def feel(cond, grip, flat, driven, now, loss):
    """Keeps the grip as it is so far, road and ground included, then takes off what the spots cost. Tyres that have driven
    less than a step ago are new."""
    for c in range(len(cond)):
        if now[c] < driven[c]:
            flat[c] = 0.0
        driven[c] = now[c]
        grip[c, 0], grip[c, 1] = cond[c, GRIP_FRONT], cond[c, GRIP_REAR]
        cond[c, GRIP_FRONT] *= 1 - loss * (flat[c, 0] + flat[c, 1])
        cond[c, GRIP_REAR] *= 1 - loss * (flat[c, 2] + flat[c, 3])


@njit(cache=True)
def slip_away(cond, locked, loss):
    """A tyre that stands still holds less than one that is about to."""
    for c in range(len(cond)):
        cond[c, GRIP_FRONT] *= 1 - 0.5 * loss * (locked[c, 0] + locked[c, 1])
        cond[c, GRIP_REAR] *= 1 - 0.5 * loss * (locked[c, 2] + locked[c, 3])


@njit(cache=True)
def overbraked(over, use, aided, full):
    """From `use` (sim/brake_use.py) to how far each wheel stands still, 0 to 1."""
    for c in range(len(over)):
        for w in range(4):
            over[c, w] = 0.0 if aided[c] else min(max((use[c, w] - 1) / (full - 1), 0.0), 1.0)


@njit(cache=True)
def grind(flat, locked, made, deepest, over, pedal, v, vy, grip, share_left, force, wetness, active, dt, p):
    """One step of wear. `grip`: per axle, share of the fitted car's. Fills `locked`, 0 rolling .. 1 standing still."""
    slide_from, slide_full, grip_from, grip_full, friction, energy, wet_share = p
    for c in range(len(v)):
        speed = np.hypot(v[c], vy[c])
        pressed = pedal[c] <= -BRAKING
        if not active[c] or speed < SLOWEST or not (pressed or over[c].any()):
            locked[c] = 0.0
            continue
        sliding = (abs(np.arctan2(vy[c], v[c])) - slide_from) / (slide_full - slide_from)
        for w in range(4):
            axle = w // 2
            weak = (grip_from - grip[c, axle]) / (grip_from - grip_full)
            share = share_left[c, axle] if w % 2 == 0 else 1 - share_left[c, axle]
            stands = locked[c, w] = min(max(sliding if pressed else 0.0, weak if pressed else 0.0, over[c, w]), 1.0)
            if stands == 0:
                continue
            load = share * force[c, LOAD_FRONT if axle == 0 else LOAD_REAR]
            rubbed = stands * friction * min(grip[c, axle], 1.0) * load * speed * dt
            before = flat[c, w]
            flat[c, w] = min(before + rubbed * (1 - (1 - wet_share) * wetness[c]) / energy, 1.0)
            made[c, w] += before < NEW_SPOT <= flat[c, w]
            deepest[c, w] = max(deepest[c, w], flat[c, w])


class FlatSpots(Effect):
    """Arrays per wheel are (n_cars, 4) in the order FL, FR, RL, RR."""

    def __init__(self, params: FlatSpotParams = FlatSpotParams()):
        self.params = p = params
        self._numbers = (np.radians(p.slide_from), np.radians(p.slide_full), p.grip_from, p.grip_full, p.friction, p.energy, p.wet_share)

    def bind(self, sim) -> None:
        n = sim.n_cars
        self.flat = np.zeros((n, 4))                     # 0 round .. 1 worst, of the tyres on the car
        self.locked = np.zeros((n, 4))                   # 0 rolling .. 1 standing still, in the last step
        self.made = np.zeros((n, 4), dtype=np.int64)     # spots since the car was placed, also on tyres already taken off
        self.deepest = np.zeros((n, 4))                  # worst since the car was placed
        self._wheels = next((e for e in sim.effects if isinstance(e, Wheels)), None)
        self._grip, self._driven, self._dry = np.ones((n, 2)), np.zeros(n), np.zeros(n)
        self._even = np.full((n, 2), 0.5)
        self.aided = np.zeros(n, dtype=bool)             # brakes that never lock for too much pedal; matters with brake_locks
        self.use, self._over = np.zeros((n, 4)), np.zeros((n, 4))  # see sim/brake_use.py; only with brake_locks
        self._sim, self._build, self._cond = sim, build_of(sim.car), None

    def renew(self, sim, c: int) -> None:
        self.flat[c] = self.locked[c] = self.made[c] = self.deepest[c] = self._driven[c] = 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        driven = self._dry if sim.condition is None else sim.condition.state.tyre_distance
        feel(cond, self._grip, self.flat, self._driven, driven, self.params.grip_loss / 2)
        if self.params.brake_locks:
            slip_away(cond, self.locked, self.params.locked_grip)
            self._cond = cond

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        left = self._even if self._wheels is None else self._wheels._left
        if self.params.brake_locks:
            brake_use(self.use, self._cond, sim.force, sim.last_pedal, sim.v, left, self._build)
            overbraked(self._over, self.use, self.aided, self.params.use_full)
        elif sim.last_pedal.min() > -BRAKING:
            self.locked[:] = 0.0
            return
        grind(self.flat, self.locked, self.made, self.deepest, self._over, sim.last_pedal, sim.v, sim.vy, self._grip,
              left, sim.force,
              self._dry if sim.wearing is None else sim.wearing.wetness, active, sim.dt, self._numbers)

    def shake(self, sim) -> np.ndarray:
        """g, amplitude at the worst wheel. Grows with the speed squared, as an unbalanced wheel does [P]."""
        return self.params.shake_g * self.flat.max(axis=1) * (sim.v / 70.0) ** 2

    def at_full_pedal(self) -> np.ndarray:
        """Share of what every tyre can hold now that a full pedal would ask for (sim/brake_use.py): what a driver can feel."""
        asked, sim = np.zeros((len(self.use), 4)), self._sim
        if self._cond is not None:
            left = self._even if self._wheels is None else self._wheels._left
            brake_use(asked, self._cond, sim.force, np.full(len(asked), -1.0), sim.v, left, self._build)
        return asked

    def channels(self) -> tuple[Channel, ...]:
        return (*(Channel(f"flat_spot_{corner}", "tyres", "%", f"flat patch on the {name} tyre, 100 the worst",
                          lambda p, i=i: 100 * self.flat[:, i]) for i, (corner, name) in enumerate(CORNERS.items())),
                *((Channel("wheels_locked", "brakes", "", "wheels that stand still now", lambda p: self.locked.sum(axis=1)),)
                  if self.params.brake_locks else ()),
                Channel("flat_shake", "chassis", "g", "shaking from flat spots", lambda p: self.shake(p.sim)))
