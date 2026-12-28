"""The ground beside the road, its kerbs, and the barrier behind it: BatchSim(..., effects=[..., RunOff(), Ride()]).

For the corrected car only: trained drivers know grass everywhere. Every wheel gets the grip of what lies below it
(asphalt, a kerb of track/kerbs.py, or the bands of track/runoff.py), its share of the rolling resistance, and the height of
the kerb under it, `rise`, which Wheels and Ride read. Wheels then weighs left and right by load. Give it after Airflow, which
multiplies drag, and before Ride.

`into_barriers(sim, far_off)` is for whoever decides which cars are out, such as a race: it stops cars at the barrier.

Resistance enters as drag, so it opposes the car's motion in any direction, and shows in the telemetry as drag. It is
taken on the car's weight alone: a fast car skims over gravel more than it digs in, and nothing published says how much
downforce adds [E]. Below SLOW it fades out, so that it can never push a car back.

Gravel traps a car by itself: a wheel that has nearly stopped sinks in and resists with more than the rear wheels can push.
Nothing decides who gets stuck; both forces are published (track/runoff.py). A race retires the car once it has stood long.
Water, if there is a Sky: grass becomes slippery, gravel does not, painted kerbs lose more than asphalt.
Left out: cars that roll over, stones on the road, and tyre barriers that give way.
[R] published, [P] physics, [E] estimate.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.track.kerbs import STEP_M, kerb_types, load_kerbs
from f1sim.track.road import KERB_GRIP
from f1sim.track.runoff import SINK_MPS, SURFACES, load_runoff

from .dynamics import COND, DRS_PEDAL
from .effects import Effect
from .weather import DAMP_MM, HALF_LANES, LANE_M, Sky

SLOW = 0.3               # m/s
WET_PAINT = 0.175        # grip that painted markings lack against the wet asphalt beside them, 15 to 20% [R]: mdpi.com/2075-4442/13/1/29
LOOSE = 0.1              # rolling resistance from which the ground counts as loose, a gravel bed
STUCK_MPS = 1.0          # m/s below which a car in a gravel bed counts as stuck
LEAST_FILM = 0.2         # least share of the grip that the weather is taken to leave, so that a ratio stays finite
WALL_HARD = 14.0         # m/s of closing speed that ends a car's race, as HARD_HIT of race/race.py [E]
SQUARE = 0.1             # sine of the angle to the barrier below which a whole side touches it [E]
WALL_FRICTION = 0.4      # of a car scraping along a barrier, as between two cars (race/contact.py) [E]
GRIP_FRONT, GRIP_REAR, DRAG = COND["grip_front"], COND["grip_rear"], COND["drag"]


@njit(cache=True)
def wetness_at(water, cells, t, share, lateral):
    """0 dry to 1 thoroughly wet, of the patch of a circuit's surface (sim/weather.py) there; beside it, of its outer lane."""
    if water.shape[0] == 0:
        return 0.0
    cell = min(max(int(share * cells[t]), 0), cells[t] - 1)
    lane = min(max(int(np.floor(lateral / LANE_M)) + HALF_LANES, 0), 2 * HALF_LANES - 1)
    depth = water[t, cell, lane]
    return depth / (depth + DAMP_MM)


@njit(cache=True)
def ground_under(grip, rolling, rise, surface, track_id, near, heading, lateral, left, right, theta, kerb, size, n, length, bands,
                 until, shares, frictions, resists, heights, widths, arms, half, water, cells, film, mu):
    """Fills `grip` (share of the road's), `rolling` and `rise` (m of kerb) per wheel (FL, FR, RL, RR), and `surface`, the
    mean grip. `frictions` and `resists`: per surface dry and wet, and at speed and at rest. `film`: grip that the weather
    leaves on the road, which will be multiplied in later and is not meant for loose ground."""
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
            held, resist, height = 1.0, 0.0, 0.0
            if beyond > 0:
                at = (near[c] + int(np.floor((arm * along - side * across) * n[t] / length[t] + 0.5))) % n[t]
                wet = wetness_at(water, cells, t, at / n[t], place)
                kind = kerb[t, at, which]
                if beyond <= widths[kind]:
                    held = KERB_GRIP * (1 - WET_PAINT * wet)
                    step = int(beyond / STEP_M)
                    low, high = heights[kind, step], heights[kind, step + 1]
                    height = size[t, at, which] * (low + (high - low) * (beyond / STEP_M - step))
                else:
                    band = 0
                    while beyond > until[t, at, which, band]:
                        band += 1
                    kind = bands[t, at, which, band]
                    held, resist = shares[kind], resists[kind, 0]
                    if frictions[kind, 0] > 0:
                        held = min((frictions[kind, 0] + (frictions[kind, 1] - frictions[kind, 0]) * wet) / (mu * film[c]), 1.0)
            grip[c, w], rolling[c, w], rise[c, w] = held, resist, height
            total += held
        surface[c] = total / 4


@njit(cache=True)
def sink_in(rolling, extra):
    """A slow wheel sinks: `extra` is what each step of the way from speed to rest adds, as a factor of `rolling`."""
    for c in range(len(rolling)):
        for w in range(4):
            if rolling[c, w] >= LOOSE:
                rolling[c, w] *= extra[c]


class RunOff(Effect):
    def bind(self, sim) -> None:
        found = [load_runoff(track) for track in sim.tracks]
        for track, beside in zip(sim.tracks, found):
            if beside is None:
                raise ValueError(f"nothing is known about the surroundings of this road: {track.name}")
        most = max(len(track.s) for track in sim.tracks)
        packed = lambda many, name: np.stack([np.resize(getattr(b, name), (most, *getattr(b, name).shape[1:])) for b in many])
        self._bands, self._until, self.barrier = (packed(found, k) for k in ("surface", "until", "barrier"))  # (tracks, stations, side, ...)
        kerbs, types = [load_kerbs(track) for track in sim.tracks], kerb_types()
        self._kind, self._size, self._heights, self._widths = packed(kerbs, "kind"), packed(kerbs, "size"), types.heights, types.width
        car, ground = sim.car, SURFACES.values()
        self._mu = (car.mu_front + car.mu_rear) / 2
        self._shares = np.array([s.share for s in ground])
        self._frictions = np.array([(s.friction or 0.0, s.wet or s.friction or 0.0) for s in ground])
        self._resists = np.array([(s.rolling, s.at_rest) for s in ground])
        self._sunk = max(s.at_rest / s.rolling for s in ground if s.rolling >= LOOSE) - 1  # one loose surface, gravel
        self._arms = np.array([car.cg_to_front, car.cg_to_front - car.wheelbase])
        self.grip, self.rolling = np.ones((sim.n_cars, 4)), np.zeros((sim.n_cars, 4))
        self.rise = np.zeros((sim.n_cars, 4))   # m that a kerb lifts (or, below zero, lowers) each wheel
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)
        self._dry = np.ones(sim.n_cars), np.zeros((0, 0, 0)), np.zeros(0, dtype=np.int64)
        self._sim = sim
        sim.runoff = self

    @property
    def stuck(self) -> np.ndarray:
        """Cars that stand in a gravel bed and cannot leave it by themselves."""
        return (self.rolling[:, 2:] >= LOOSE).all(axis=1) & (np.hypot(self._sim.v, self._sim.vy) < STUCK_MPS)

    def look(self, sim) -> np.ndarray:
        """Mean grip under each car; BatchSim asks before any effect acts, so the weather's film is that of the last step."""
        surface = np.ones(sim.n_cars)
        film, water, cells = self._dry
        if self._sky is not None:
            film, water, cells = np.maximum(self._sky.grip, LEAST_FILM), self._sky.water, self._sky.patches
        ground_under(self.grip, self.rolling, self.rise, surface, sim.track_id, sim.near, sim.heading, sim.lateral, sim.left,
                     sim.right, sim._theta, self._kind, self._size, sim._n, sim._length, self._bands, self._until, self._shares,
                     self._frictions, self._resists, self._heights, self._widths, self._arms, 0.5 * sim.car.track_width, water,
                     cells, film, self._mu)
        if (self.rolling >= LOOSE).any():
            sink_in(self.rolling, 1 + self._sunk * np.exp(-np.hypot(sim.v, sim.vy) / SINK_MPS))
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
        resist = np.maximum(resist - self._spinning(sim, actions[:, 1]), 0.0)
        car, speed = sim.car, np.maximum(np.hypot(sim.v, sim.vy), SLOW)
        flap = sim.drs_allowed & sim._drs[sim.track_id, sim.near] & (actions[:, 1] > DRS_PEDAL)  # as dynamics.drive_car
        area = car.drag_area * np.where(flap, car.drs_drag, 1.0)
        cond[:, DRAG] += resist * (car.mass + cond[:, COND["extra_mass"]]) * GRAVITY / (0.5 * AIR_DENSITY * speed**2 * area)

    def _spinning(self, sim, pedal) -> np.ndarray:
        """Push of the rear wheels, per newton of weight, that the simulator leaves out on loose ground. It lets them drive
        with `car.traction` of their grip, measured on asphalt. The friction of loose ground was measured with sliding wheels,
        so spinning ones push with all of it [P]. It is taken off the resistance, which it cannot turn into a push."""
        car = sim.car
        loose = np.where(self.rolling[:, 2:] > 0, self.grip[:, 2:], 0.0).mean(axis=1) * self._mu
        return (1 - car.traction) * loose * car.cg_to_front / car.wheelbase * np.clip(pedal, 0, 1)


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
        out[c] = _stop(sim, c, angle[c], side[c], deep[c])
    return out


def _stop(sim, c: int, angle: float, side: float, deep: float) -> bool:
    """Puts car c back in front of the barrier and stops the part of it that hit. Returns whether that ends its race.

    The push acts where the car touches, so it also turns the car along the barrier, as in race/contact.py [P]."""
    car, theta = sim.car, sim._theta[sim.track_id[c], sim.near[c]]
    sim.x[c] += side * deep * np.sin(theta)
    sim.y[c] -= side * deep * np.cos(theta)
    ahead, left = side * np.sin(angle), side * np.cos(angle)  # towards the barrier, seen from the car
    # The corner that touches; a car that meets it squarely touches with a whole side, which turns nothing.
    front, flank = 0.5 * car.length * np.clip(ahead / SQUARE, -1, 1), 0.5 * car.width * np.clip(left / SQUARE, -1, 1)
    arm = front * left - flank * ahead
    closing = sim.v[c] * ahead + sim.vy[c] * left + sim.yaw_rate[c] * arm
    hard = closing > WALL_HARD
    if closing > 0:
        damage = next((e for e in sim.effects if hasattr(e, "hit")), None)
        mass = car.mass + sim.cond[c, COND["extra_mass"]]
        push = closing / (1 / mass + arm**2 / car.yaw_inertia)
        if damage is not None and damage.crash is not None:
            crush = np.sqrt((1 - damage.crash.barrier_takes) * push * closing / mass)  # energy left to the car, as in race/contact.py [P]
            damage.struck(sim, np.array([c]), np.array([[crush, front, flank, abs(ahead)]]), wall=True)
            hard = crush > damage.crash.wreck
        elif damage is not None:
            damage.hit(np.array([c]), np.array([closing]), np.array([sim.v[c] * ahead > 0]))
        along = sim.v[c] * left - sim.vy[c] * ahead
        rub = np.sign(along) * min(abs(along), WALL_FRICTION * push / mass)  # at the centre of mass: turns nothing [E]
        sim.v[c] -= push / mass * ahead + rub * left
        sim.vy[c] -= push / mass * left - rub * ahead
        sim.yaw_rate[c] -= push * arm / car.yaw_inertia
    sim.relocate(c)
    return hard
