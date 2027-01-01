"""What a driver knows beyond the road and the cars around (sights.py): its tyres and brakes in detail, dirty air, where to brake,
the state of the race, DRS, more about the four nearest cars, kerbs, what the team says, what kind of driver it is, the grip it felt
so far, the temperatures of the day, how long its switches stay as they are, what is broken, penalties, its team-mate, and whether the one
move that defends is used up. Other cars are seen as late as people see them (reaction.py).

    aware = Awareness(sim); aware.meet(race, present); aware.update(cars); aware.look()     (cars, SIZE) numbers of about -1..1

The simulator knows most of it. What it cannot know is in `aware.told` (Told): in a race it comes from the race, in training it is
drawn for every run (rl/tales.py). A driver has no memory, so where a rival is weak is worked out here as well: how long
every car took through each corner, over its last laps.

A place that does not exist (no car there, no DRS zone) is 0 in all its numbers. Distances count as 1 at the thing itself and
0 at the reach given below or further away. All scales are [E]; learners scale the numbers again by what they meet.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from f1sim.sim.damage import BRAKES
from f1sim.sim.dynamics import COND, FORCE

from .groups import check_race, group
from .moves import Moves
from .neighbours import _pick
from .reaction import Reaction

NEAREST, SIGHT_M = 2, 120.0             # the same cars as in sights.py
GROUPS = (("own tyres", 12), ("brakes", 2), ("dirty air", 2), ("braking point", 2), ("race", 4), ("drs", 2), ("cars around", 12),
          ("kerbs", 4), ("team", 4), ("blue flag and pit entry", 2), ("traits", 2), ("detection line", 1), ("corners", 6),
          ("last straight", 2), ("must stop", 2), ("stake", 1), ("style", 4), ("felt grip", 2), ("day", 2), ("switch", 1),
          ("damage", 7), ("penalties", 4), ("team-mate", 2), ("moves", 1))
SIZE = sum(n for _, n in GROUPS)
KINDS = 5                               # of tyres: soft, medium, hard, intermediate, wet
OF_KIND = np.array([1.0, 0.67, 0.33, -0.5, -1.0])   # one number for the tyres of another car, 0 without one
TYRE_C, DISC_C, DISC_MID_C = 30.0, 400.0, 600.0
AGE_LAPS, FIELD, LAPS = 20.0, 16, 40.0
AIR = 3.0                               # times the share of the downforce that is lost
BRAKE_M, DRS_M, PIT_M = 300.0, 500.0, 500.0
SLOWER_MPS, GAP_S, HEADING, KERB_M = 50.0, 5.0, 2.0, 0.1
KERB_AHEAD_M = 50.0
CORNER_S, STRAIGHT_MPS = 0.3, 5.0       # a difference that counts as 1
MOST = 1.5
FELT_FROM, FELT_ALL, FEEL_S = 0.6, 0.9, 0.5      # share of its grip from which a tyre tells something, and everything; how long that takes
FELT = 10.0                             # times the share of grip more or less than usual: 10% is 1
AIR_C, ROAD_C = (25.0, 10.0), (40.0, 15.0)      # the usual temperature, and what more counts as 1
STRIKES, PENALTY_S = 4.0, 10.0          # times off the road, and seconds still to serve, that count as 1
BROKEN, POWER_LOST, BRAKES_LOST = 2.0, 5.0, 2.5     # times the share that is broken; of the power; of the brakes
STEP_M = 5.0                            # of the tables along the road
BRAKING, LEAST_DROP, BIG_DROP = -5.0, 5.0, 25.0   # m/s^2 in the plan; m/s that a corner takes off; the same after a long straight
JOIN_M, EXIT_M = 30.0, 150.0            # braking zones nearer than this are one; a corner is timed until so far after its slowest point
LATEST = 0.5                            # weight of the last lap in a car's time through a corner


class Told:
    """One number per car, each about -1..1 unless it says otherwise. As made: an ordinary moment of a race."""

    def __init__(self, n: int):
        self.position = np.full(n, 8.0)       # 1 is the leader
        self.laps_left = np.full(n, 20.0)
        self.push = np.zeros(n)               # -1 save the car, 1 push
        self.let_by = np.zeros(n)             # 1: let the team-mate behind by; -1: stay behind the one ahead
        self.stop = np.zeros(n)               # 1: come in on this lap
        self.fuel = np.zeros(n)               # below 0: too little to finish at this rate; 1 is 5% of what is needed
        self.blue = np.zeros(n)               # 1: a car that laps this one is close behind
        self.aggression, self.consistency = np.zeros(n), np.zeros(n)
        self.must_stop = np.zeros(n)          # 1: has to stop for tyres before the end
        self.stake = np.full(n, 0.5)          # 0 nothing to lose, 1 a title
        self.style = np.zeros((n, 4))         # throttle build-up, coasting, turn-in, care for the tyres
        self.strikes = np.zeros(n)            # times over the track limits so far; the fourth costs 5 s, and so does each one after it
        self.penalty = np.zeros(n)            # s of penalties that are not served yet
        self.mate = np.full(n, -1)            # the other car of the team, -1 without one


class Feel:
    """How much more or less grip than usual each axle turned out to have, apart from what the tyres, the road and the weather explain.

    A driver learns that from corners and braking, not on a straight: the guess moves only while the axle works hard."""

    def __init__(self, sim):
        self._sim, self.grip = sim, np.ones((sim.n_cars, 2))

    def restart(self, cars) -> None:
        self.grip[cars] = 1.0

    def update(self) -> None:
        """Once per step, after it."""
        sim = self._sim
        used = sim.force[:, [FORCE["used_front"], FORCE["used_rear"]]]
        learnt = np.clip((used - FELT_FROM) / (FELT_ALL - FELT_FROM), 0.0, 1.0) * min(sim.dt / FEEL_S, 1.0)
        self.grip += learnt * (sim.cond[:, [COND["grip_front"], COND["grip_rear"]]] - self.grip)


class Corners:
    """Braking points and corners of one circuit, from the plan of the rule driver, and how each car did in them."""

    def __init__(self, sim):
        from f1sim.sim.expert import plan_for     # these load the planners, which a table of names does not need
        from f1sim.sim.hands import in_this_air
        from f1sim.sim.practice import World
        from .drivers import LINE_AIR_STEP

        car = in_this_air(sim, LINE_AIR_STEP)       # the plan that the rule drivers follow, so it is worked out only once
        plan, self.length = plan_for(sim.names[0], car, fast=True, world=World.of(sim)), sim.tracks[0].length
        n = int(self.length / STEP_M)
        order = np.argsort(plan.line.station_s)
        place = np.arange(n) * self.length / n
        self.line = np.interp(sim.tracks[0].s, plan.line.station_s[order], plan.line.offset[order], period=self.length)    # m left of the middle
        speed = np.interp(place, plan.line.station_s[order], np.asarray(plan.speed)[order], period=self.length)
        self.start, self.slowest, self.end, self.speed, drop = _zones(speed, self.length / n)
        ahead = (self.start[None, :] - place[:, None]) % self.length
        inside = (place[:, None] - self.start[None, :]) % self.length
        long = (self.slowest - self.start) % self.length
        count = len(self.start)
        self.coming = np.argmin(ahead, axis=1)                 # the next corner that has not begun
        braking = inside < long[None, :]
        self.target = np.where(braking.any(axis=1), braking.argmax(axis=1), self.coming)    # the corner to slow down for
        self.to_brake = np.where(braking.any(axis=1), 0.0, ahead[np.arange(n), self.coming])
        within = inside < ((self.end - self.start) % self.length)[None, :]
        self.within = np.where(within.any(axis=1), within.argmax(axis=1), -1)
        big = np.flatnonzero(drop >= min(BIG_DROP, drop.max()))
        self.last_big = big[np.argmin(inside[:, big], axis=1)]
        self.next = (self.coming[:, None] + np.arange(3)) % count
        self.seconds, self.top = np.full((2, sim.n_cars, count), np.nan)
        self._in, self._since, self._entry = np.full(sim.n_cars, -1), np.full(sim.n_cars, np.nan), np.zeros(sim.n_cars)

    def at(self, s: np.ndarray) -> np.ndarray:
        return (s / self.length * len(self.coming)).astype(int) % len(self.coming)

    def restart(self, cars) -> None:
        """These cars were put somewhere else. Nothing is known of them until `suppose` or their first corner."""
        self._in[cars], self._since[cars] = -1, np.nan
        self.seconds[cars] = self.top[cars] = np.nan

    def suppose(self, c: int, seconds: np.ndarray, top: np.ndarray) -> None:
        self.seconds[c], self.top[c] = seconds, top

    def update(self, now: float, s: np.ndarray, v: np.ndarray) -> list[tuple[int, int, float, float]]:
        """Once per step. Returns (car, corner, seconds, speed at its braking point) of every corner that was just finished."""
        here, fast, done = self.within[self.at(s)], np.maximum(v, 1.0), []
        for c in np.flatnonzero(here != self._in):
            k = self._in[c]
            if k >= 0 and np.isfinite(self._since[c]):
                over = (s[c] - self.end[k] + self.length / 2) % self.length - self.length / 2
                if 0 <= over < 2 * STEP_M + 0.1 * fast[c]:        # it came out at the end and was not turned round or moved
                    took = now - over / fast[c] - self._since[c]
                    for table, value in ((self.seconds, took), (self.top, self._entry[c])):
                        table[c, k] = value if np.isnan(table[c, k]) else (1 - LATEST) * table[c, k] + LATEST * value
                    done.append((int(c), int(k), float(took), float(self._entry[c])))
            k = self._in[c] = here[c]
            into = (s[c] - self.start[k]) % self.length if k >= 0 else np.inf
            self._since[c] = now - into / fast[c] if into < 2 * STEP_M + 0.1 * fast[c] else np.nan
            self._entry[c] = v[c]
        return done


def _zones(speed: np.ndarray, step: float) -> tuple[np.ndarray, ...]:
    """Start, slowest point and end in m of every corner that needs the brakes, its lowest speed, and what it takes off."""
    n = len(speed)
    accel = speed * (np.roll(speed, -1) - np.roll(speed, 1)) / (2 * step)
    first = int(np.argmax(speed))                               # nobody brakes at the fastest place
    braking = np.roll(accel < BRAKING, -first)
    begins = np.flatnonzero(braking & ~np.roll(braking, 1))
    ends = np.flatnonzero(braking & ~np.roll(braking, -1))
    keep = np.append(True, (begins[1:] - ends[:-1]) * step >= JOIN_M)
    begins = begins[keep]
    v, found = np.roll(speed, -first), []
    for a, b in zip(begins, np.append(begins[1:], n)):
        low = a + int(np.argmin(v[a:b]))
        if v[a] - v[low] >= LEAST_DROP:
            found.append((a, low, v[low], v[a] - v[low]))
    if not found:
        found = [(0, int(np.argmin(v)), v.min(), v[0] - v.min())]
    a, low, slow, drop = (np.array(column) for column in zip(*found))
    end = np.minimum(low + int(EXIT_M / step), np.append(a[1:], n + a[0]) - 1)
    metres = lambda k: ((k + first) % n) * step
    return metres(a), metres(low), metres(end), slow.astype(float), drop.astype(float)


@njit(cache=True)
def _nearest_cars(s, lap_length, race, active, k, reach):
    out = np.full((len(s), 2 * k), -1)
    cars, starts = group(race, active)
    distance = np.empty(2 * k)
    for r in range(len(starts) - 1):
        same = cars[starts[r]:starts[r + 1]]
        for a in same:
            _pick(a, same, s, lap_length[a], k, reach, out[a], distance)
    return out


def _near(metres: np.ndarray, reach: float) -> np.ndarray:
    return np.maximum(1.0 - metres / reach, 0.0)


class Awareness:
    def __init__(self, sim):
        from .pitlane import pit_lane
        from .drs_lines import DETECTION_2025
        from .race import DETECTION_BEFORE_M, _zones as drs_zones
        from f1sim.sim.damage import Damage
        from f1sim.sim.pressure import Pressures
        from f1sim.sim.weather import Sky

        if sim.condition is None or len(sim.tracks) != 1:
            raise ValueError("this needs one circuit and a simulation with wearing=True")
        self._sim, n, track = sim, sim.n_cars, sim.tracks[0]
        self.told, self.corners, self.feel = Told(n), Corners(sim), Feel(sim)
        self.reaction, self.moves = Reaction(sim), Moves(sim, self.corners)
        self.damage, self._pressures = (next((e for e in sim.effects if isinstance(e, kind)), None) for kind in (Damage, Pressures))
        self.switch_wait = np.zeros(n)     # share of the time for which the switches stay as they are; cockpit.py sets it
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)
        self._length = np.full(n, track.length)
        zones = drs_zones(sim.roads[0].drs, track)
        self.zones = np.array(zones, dtype=float).reshape(-1, 2)
        guessed = (self.zones[:, 0] - DETECTION_BEFORE_M) % track.length
        self.detection = np.array(DETECTION_2025.get(sim.names[0], guessed), dtype=float)      # as full_race sets them
        self.eligible = np.zeros((n, len(zones)), dtype=bool)      # for each zone, as Race.eligible
        self._pit = pit_lane(track).entry_s
        self._kerb = _kerb_heights(sim)
        self._per_m = len(track.s) / track.length
        table = sim.condition._table
        self._ideal = np.array(table["ideal_temp"], dtype=float).reshape(n, -1), np.array(table["ideal_shift"], dtype=float).reshape(n, -1)
        self.meet(np.arange(n), np.ones(n, dtype=bool))

    def meet(self, race: np.ndarray, present: np.ndarray) -> None:
        """`race`: which race each car is in. `present`: cars that others can meet; one that is not meets nobody either."""
        self.race, self.present = race, present

    def nearest(self) -> np.ndarray:
        """(cars, 2 * NEAREST): the cars of sights.py in the same order, -1 where there is none."""
        s = self._sim.s % self._length
        return _nearest_cars(s, self._length, check_race(self.race), np.asarray(self.present, dtype=np.bool_), NEAREST, SIGHT_M)

    def live(self) -> np.ndarray:
        """Once per step, after it: what a driver feels, sees and has done. Returns who moved to defend where the rules forbid it."""
        self.feel.update()
        self.reaction.note()
        s = self._sim.s % self._length
        near = _nearest_cars(s, self._length, check_race(self.race), np.asarray(self.present, dtype=np.bool_), 1, SIGHT_M)[:, 1]
        return self.moves.update(np.where(near >= 0, (s - s[near]) % self._length, np.inf))

    def look(self) -> np.ndarray:
        sim, told, rows = self._sim, self.told, np.arange(self._sim.n_cars)
        others = self.nearest()
        first, there = others[:, [0, NEAREST]], others[:, [0, NEAREST]] >= 0       # the car ahead and the car behind
        columns = [self._tyres(), np.column_stack([sim.condition.state.disc_front, sim.condition.state.disc_rear]) / DISC_C - DISC_MID_C / DISC_C,
                   AIR * (1 - sim.cond[:, [COND["lift_front"], COND["lift_rear"]]]), self._braking(),
                   self._race(first, there), self._drs(rows), self._around(others), self._kerbs(),
                   np.column_stack([told.push, told.let_by, told.stop, told.fuel]),
                   np.column_stack([told.blue, _near((self._pit - sim.s) % self._length, PIT_M)]),
                   np.column_stack([told.aggression, told.consistency]), self._to_detection(),
                   *self._history(rows, first, there), told.must_stop[first] * there, told.stake, told.style,
                   FELT * (self.feel.grip - 1), self._day(), self.switch_wait,
                   self._broken(), told.strikes / STRIKES, told.penalty / PENALTY_S, told.penalty[first] * there / PENALTY_S,
                   (told.mate[:, None] == first) * there, self.moves.used]
        return np.clip(np.column_stack(columns), -MOST, MOST).astype(np.float32)

    def _tyres(self) -> np.ndarray:
        s, kind = self._sim.condition.state, self._sim.condition.state.compound
        best, shift = self._ideal[0][np.arange(len(kind)), kind][:, None], self._ideal[1]
        off = lambda front, rear: (np.column_stack([front, rear]) - best - shift) / TYRE_C
        return np.column_stack([np.eye(KINDS)[kind], s.wear_front, s.wear_rear, off(s.surface_front, s.surface_rear),
                                off(s.core_front, s.core_rear), s.tyre_laps / AGE_LAPS])

    def _day(self) -> np.ndarray:
        out = np.zeros((self._sim.n_cars, 2))
        if self._sky:
            w = self._sky.weather
            out[:] = (w.air_temp - AIR_C[0]) / AIR_C[1], (w.road_temp - ROAD_C[0]) / ROAD_C[1]
        return out

    def _broken(self) -> np.ndarray:
        """Downforce lost in front and behind, the side that it is broken on (1 left), the worst wheel, a flat tyre (1 left, -1 right),
        and what is gone of the power and the brakes."""
        out, d = np.zeros((self._sim.n_cars, 7)), self.damage
        if d is None:
            return out
        nose, floor, nose_side, floor_side, wheels = d.felt()
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = BROKEN * nose, BROKEN * floor, BROKEN * (nose_side + floor_side), 1 - wheels.min(axis=1)
        if self._pressures is not None:
            flat = self._pressures.punctured
            out[:, 4] = np.where(flat[:, [0, 2]].any(axis=1), 1.0, -1.0 * flat[:, [1, 3]].any(axis=1))
        out[:, 5] = POWER_LOST * (1 - np.where(d.failed, d._limp, 1.0).prod(axis=1))
        out[:, 6] = BRAKES_LOST * (1 - d.params.limp_brakes) * d.failed[:, BRAKES]
        return out

    def _braking(self) -> np.ndarray:
        corners, sim = self.corners, self._sim
        at = corners.at(sim.s)
        return np.column_stack([_near(corners.to_brake[at], BRAKE_M), (sim.v - corners.speed[corners.target[at]]) / SLOWER_MPS])

    def _race(self, first: np.ndarray, there: np.ndarray) -> np.ndarray:
        sim, told = self._sim, self.told
        metres = np.abs((sim.s[first] - sim.s[:, None] + self._length[:, None] / 2) % self._length[:, None] - self._length[:, None] / 2)
        follows = np.column_stack([sim.v, sim.v[first[:, 1]]])                     # the time that the car behind of the two needs
        gap = _near(metres / np.maximum(follows, 5.0), GAP_S) * there
        middle = (1 + FIELD) / 2
        return np.column_stack([(told.position - middle) / (middle - 1), told.laps_left / LAPS, gap])

    def _drs(self, rows: np.ndarray) -> np.ndarray:
        """Whether the flap may open in the zone that comes next, or in this one, and how near that is."""
        if not len(self.zones):
            return np.zeros((len(rows), 2))
        s, length = self._sim.s[:, None], self._length[:, None]
        inside = (s - self.zones[:, 0]) % length < (self.zones[:, 1] - self.zones[:, 0]) % length
        ahead = np.where(inside, 0.0, (self.zones[:, 0] - s) % length)
        which = ahead.argmin(axis=1)
        return np.column_stack([self.eligible[rows, which], _near(ahead[rows, which], DRS_M)])

    def _to_detection(self) -> np.ndarray:
        if not len(self.detection):
            return np.zeros(self._sim.n_cars)
        return _near(((self.detection - self._sim.s[:, None]) % self._length[:, None]).min(axis=1), DRS_M)

    def _around(self, others: np.ndarray) -> np.ndarray:
        sim, state, there = self._sim, self._sim.condition.state, others >= 0
        turned = (sim.heading[others] - sim.heading[:, None] + np.pi) % (2 * np.pi) - np.pi
        return np.column_stack([there * HEADING * turned, there * OF_KIND[state.compound[others]], there * state.tyre_laps[others] / AGE_LAPS])

    def _kerbs(self) -> np.ndarray:
        near, n = self._sim.near, len(self._kerb)
        return np.column_stack([self._kerb[near], self._kerb[(near + int(KERB_AHEAD_M * self._per_m)) % n]]) / KERB_M

    def _history(self, rows: np.ndarray, first: np.ndarray, there: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Time won against the car ahead and the car behind in the next three corners, and speed at the end of the last straight."""
        corners = self.corners
        at = corners.at(self._sim.s)
        mine, big = corners.next[at], corners.last_big[at]
        won = [there[:, [k]] * (corners.seconds[first[:, [k]], mine] - corners.seconds[rows[:, None], mine]) / CORNER_S for k in (0, 1)]
        faster = there * (corners.top[rows, big][:, None] - corners.top[first, big[:, None]]) / STRAIGHT_MPS
        return np.nan_to_num(np.column_stack(won)), np.nan_to_num(faster)


def _kerb_heights(sim) -> np.ndarray:
    """(stations, 2) m, left and right: the most that a kerb there lifts a wheel, or drops it."""
    from f1sim.track.kerbs import kerb_types, load_kerbs

    known = load_kerbs(sim.tracks[0])
    if known is None:
        return np.repeat(0.03 * sim.roads[0].kerb[:, None], 2, axis=1)
    heights = kerb_types().heights
    peak = heights[np.arange(len(heights)), np.abs(heights).argmax(axis=1)]
    return peak[known.kind] * known.size


__all__ = ["Awareness", "Corners", "GROUPS", "SIZE", "Told"]
