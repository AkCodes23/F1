"""The ground beside the road, and the barrier behind it: BatchSim(..., effects=[..., RunOff(), Ride()]).

For the corrected car only: trained drivers know grass everywhere. Every wheel gets the grip of what lies below it
(asphalt, kerb, or the bands of track/runoff.py) and its share of the rolling resistance. Wheels then weighs left and
right by load. Give it after Airflow, which multiplies drag, and before Ride.

`into_barriers(sim, far_off)` is for whoever decides which cars are out, such as a race: it stops cars at the barrier.

Resistance enters as drag, so it opposes the car's motion in any direction, and shows in the telemetry as drag. It is
taken on the car's weight alone: a fast car skims over gravel more than it digs in, and nothing published says how much
downforce adds [E]. Below SLOW it fades out, so that it can never push a car back.
Left out: cars that get stuck in gravel or roll over, stones on the road, and tyre barriers that give way.
[P] physics, [E] estimate.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.track.road import KERB_GRIP, KERB_WIDTH_M
from f1sim.track.runoff import SURFACES, load_runoff

from .dynamics import COND, DRS_PEDAL
from .effects import Effect

SLOW = 3.0               # m/s
WALL_HARD = 14.0         # m/s of closing speed that ends a car's race, as HARD_HIT of race/race.py [E]
SQUARE = 0.1             # sine of the angle to the barrier below which a whole side touches it [E]
WALL_FRICTION = 0.4      # of a car scraping along a barrier, as between two cars (race/contact.py) [E]
GRIP_FRONT, GRIP_REAR, DRAG = COND["grip_front"], COND["grip_rear"], COND["drag"]


@njit(cache=True)
def ground_under(grip, rolling, surface, track_id, near, heading, lateral, left, right, theta, kerb, n, length, bands, until,
                 grips, resists, arms, half):
    """Fills `grip` (share of the road's) and `rolling` per wheel (FL, FR, RL, RR), and `surface`, the mean grip."""
    for c in range(len(near)):
        t = track_id[c]
        angle = heading[c] - theta[t, near[c]]
        along, across = np.cos(angle), np.sin(angle)
        total = 0.0
        for w in range(4):
            arm, side = arms[w // 2], half if w % 2 == 0 else -half
            place = lateral[c] + arm * across + side * along
            over_left, over_right = place - left[c], -place - right[c]
            beyond, which = (over_left, 0) if over_left > over_right else (over_right, 1)
            held, resist = 1.0, 0.0
            if beyond > 0:
                at = (near[c] + int(np.floor((arm * along - side * across) * n[t] / length[t] + 0.5))) % n[t]
                if kerb[t, at] and beyond <= KERB_WIDTH_M:
                    held = KERB_GRIP
                else:
                    band = 0
                    while beyond > until[t, at, which, band]:
                        band += 1
                    kind = bands[t, at, which, band]
                    held, resist = grips[kind], resists[kind]
            grip[c, w], rolling[c, w] = held, resist
            total += held
        surface[c] = total / 4


class RunOff(Effect):
    def bind(self, sim) -> None:
        found = [load_runoff(track) for track in sim.tracks]
        for track, beside in zip(sim.tracks, found):
            if beside is None:
                raise ValueError(f"nothing is known about the surroundings of this road: {track.name}")
        size = max(len(track.s) for track in sim.tracks)
        packed = lambda name: np.stack([np.resize(getattr(b, name), (size, *getattr(b, name).shape[1:])) for b in found])
        self._bands, self._until, self.barrier = packed("surface"), packed("until"), packed("barrier")  # (tracks, stations, side, ...)
        car = sim.car
        mu = (car.mu_front + car.mu_rear) / 2
        self._grips = np.array([s.share if s.friction is None else min(s.friction / mu, 1.0) for s in SURFACES.values()])
        self._resists = np.array([s.rolling for s in SURFACES.values()])
        self._arms = np.array([car.cg_to_front, car.cg_to_front - car.wheelbase])
        self.grip, self.rolling = np.ones((sim.n_cars, 4)), np.zeros((sim.n_cars, 4))
        sim.runoff = self

    def look(self, sim) -> np.ndarray:
        """Mean grip under each car; BatchSim asks before any effect acts."""
        surface = np.ones(sim.n_cars)
        ground_under(self.grip, self.rolling, surface, sim.track_id, sim.near, sim.heading, sim.lateral, sim.left, sim.right,
                     sim._theta, sim._kerb, sim._n, sim._length, self._bands, self._until, self._grips, self._resists,
                     self._arms, 0.5 * sim.car.track_width)
        return surface

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        """BatchSim has given both axles the mean of the car; from here on each has its own."""
        if sim.plain:
            return
        cond[:, GRIP_FRONT] *= self.grip[:, :2].mean(axis=1) / sim.surface
        cond[:, GRIP_REAR] *= self.grip[:, 2:].mean(axis=1) / sim.surface
        resist = self.rolling.mean(axis=1)
        if not resist.any():
            return
        car, speed = sim.car, np.maximum(np.hypot(sim.v, sim.vy), SLOW)
        flap = sim.drs_allowed & sim._drs[sim.track_id, sim.near] & (actions[:, 1] > DRS_PEDAL)  # as dynamics.drive_car
        area = car.drag_area * np.where(flap, car.drs_drag, 1.0)
        cond[:, DRAG] += resist * (car.mass + cond[:, COND["extra_mass"]]) * GRAVITY / (0.5 * AIR_DENSITY * speed**2 * area)


def into_barriers(sim, far_off: float) -> np.ndarray:
    """Cars whose race ends beside the road. Call once a step; cars that touch a barrier are stopped by it.

    Without RunOff nothing is known about barriers: a car more than `far_off` m beyond the line is out, as before.
    """
    over_left, over_right = sim.lateral - sim.left, -sim.lateral - sim.right
    beyond = np.maximum(over_left, over_right)
    if sim.runoff is None:
        return (beyond > far_off) & ~sim.held
    at = (sim.track_id, sim.near)
    angle, side = sim.heading - sim._theta[at], np.where(over_left > over_right, 1.0, -1.0)
    reach = 0.5 * (sim.car.length * np.abs(np.sin(angle)) + sim.car.width * np.abs(np.cos(angle)))
    deep = beyond + reach - sim.runoff.barrier[(*at, (side < 0).astype(int))]
    out = np.zeros(sim.n_cars, dtype=bool)
    for c in np.flatnonzero((deep > 0) & ~sim.held):  # few cars, if any
        out[c] = _stop(sim, c, angle[c], side[c], deep[c]) > WALL_HARD
    return out


def _stop(sim, c: int, angle: float, side: float, deep: float) -> float:
    """Puts car c back in front of the barrier and stops the part of it that hit. Returns its speed towards it, m/s.

    The push acts where the car touches, so it also turns the car along the barrier, as in race/contact.py [P]."""
    car, theta = sim.car, sim._theta[sim.track_id[c], sim.near[c]]
    sim.x[c] += side * deep * np.sin(theta)
    sim.y[c] -= side * deep * np.cos(theta)
    ahead, left = side * np.sin(angle), side * np.cos(angle)  # towards the barrier, seen from the car
    # The corner that touches; a car that meets it squarely touches with a whole side, which turns nothing.
    front, flank = 0.5 * car.length * np.clip(ahead / SQUARE, -1, 1), 0.5 * car.width * np.clip(left / SQUARE, -1, 1)
    arm = front * left - flank * ahead
    closing = sim.v[c] * ahead + sim.vy[c] * left + sim.yaw_rate[c] * arm
    if closing > 0:
        damage = next((e for e in sim.effects if hasattr(e, "hit")), None)
        if damage is not None:
            damage.hit(np.array([c]), np.array([closing]), np.array([sim.v[c] * ahead > 0]))
        mass = car.mass + sim.cond[c, COND["extra_mass"]]
        push = closing / (1 / mass + arm**2 / car.yaw_inertia)
        along = sim.v[c] * left - sim.vy[c] * ahead
        rub = np.sign(along) * min(abs(along), WALL_FRICTION * push / mass)  # at the centre of mass: turns nothing [E]
        sim.v[c] -= push / mass * ahead + rub * left
        sim.vy[c] -= push / mass * left - rub * ahead
        sim.yaw_rate[c] -= push * arm / car.yaw_inertia
    sim.relocate(c)
    return max(closing, 0.0)
