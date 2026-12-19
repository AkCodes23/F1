"""Pit stops in a Race: who stops when, the drive through the pit lane, and fresh tyres.

`decide` (strategy.py) is asked once a lap, shortly before the pit entry. A car that stops leaves the physics at the
entry and is moved along the lane: braking to the limit, to its box, standing, and back to the exit. Cars in the lane
do not touch or tow the cars on the circuit. The lane itself is approximate (pitlane.py).
A flat tyre or a broken nose (the effect Damage) brings a car in at once, whatever the strategist says.

[R] published, [E] estimate. Left out: slow stops, unsafe releases, speeding penalties and a limited number of sets.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.condition_params import HARD, MEDIUM, SOFT
from f1sim.sim.batch import cached_profile
from f1sim.sim.weather import Sky

from .pitlane import LANE_TO_BOX_M, _smooth, pit_lane
from .strategy import Decision, Situation, StintModel, best_plan, decide

STAND_S = 2.5            # s in the box [E], a normal modern stop
BRAKING, PULLING = 35.0, 10.0  # m/s^2 in the lane [E]
ASK_M = 500.0            # this far before the entry the decision is taken [E]
LATE_M = 200.0           # a damaged car can still be called in this far before it [E]
BOX_TURN_M = 14.0        # m before and after the box in which the car moves over [E]
QUEUE_M = 8.0            # m between noses in the lane
CLEAR_AHEAD_M, CLEAR_BEHIND_M, CLEAR_SIDE_M = 8.0, 12.0, 3.0  # a car this near keeps another one in the lane
EXIT_LOOK_M, EXIT_SHARE, EXIT_BRAKING = 300.0, 0.9, 12.0  # m, share of the ideal speed, m/s^2 [E]
LOST_OUTSIDE_S = 1.5     # s lost on the way in and out besides the lane itself [E]
TREND_LAPS = 2           # laps over which the change of the water is judged [E]
OTHER_PLAN_EVERY = 3     # every third car starts on the second-best tyre, so that plans differ [E]


class PitStops:
    """`inside`: cars in the lane. `stops`, `used`, `log`: what happened so far. `calls`: cars that will come in."""

    def __init__(self, race, model: StintModel | None = None, strategist=decide):
        sim, n = race.sim, race.sim.n_cars
        if sim.wearing is None:
            raise ValueError("pit stops need a race with wearing=True")
        self.race, self._strategist = race, strategist
        self.lane = pit_lane(sim.tracks[0])
        self._lap = sim.tracks[0].length
        ideal = cached_profile(sim.names[0], sim.car)
        self.model = model or StintModel(base=float(np.mean(1 / ideal) * self._lap))
        self._ideal, self._at = ideal, sim.tracks[0].s
        self.entry_speed = float(np.sqrt(self.lane.speed_limit**2 + 2 * BRAKING * self.lane.limit_start))
        self.pit_loss = self._loss(ideal)
        self.inside, self.calls = np.zeros(n, dtype=bool), np.full(n, -1)
        self.stops, self.used = np.zeros(n, dtype=np.int64), [() for _ in range(n)]
        self.log: list[tuple[int, int, Decision]] = []  # (car, laps done at the stop, why)
        self._d, self._stand, self._served = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        self.own_call = np.zeros(n, dtype=bool)  # a person drives and says when to stop, with `request`
        self._repair = np.zeros(n)  # s that a stop takes longer
        self._fitted_at, self._asked = np.zeros(n), np.zeros(n, dtype=bool)
        self._join = np.zeros((n, 3))  # from the lane to where the car left the road; fades out along the entry
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)

    def choose_start_tyres(self, laps: int) -> list[int]:
        """Compound per car: the one the best plan starts on, and the next best for some."""
        ranked = self._ranked_tyres(laps) or [MEDIUM]
        return [ranked[min(len(ranked) - 1, c % OTHER_PLAN_EVERY == OTHER_PLAN_EVERY - 1)] for c in range(len(self.used))]

    def _ranked_tyres(self, laps: int) -> list[int]:
        """Compounds to start so many laps on, the fastest plan first."""
        water = self._water_ahead(np.arange(laps) + 0.5)  # half-way round each lap
        choices = (SOFT, MEDIUM, HARD) if not water.any() else range(5)
        plans = {}
        for kind in choices:
            try:
                plans[kind] = best_plan(self.model, laps, self.pit_loss, compound=kind, water=water).time
            except ValueError:  # this tyre cannot start a legal race of this length
                continue
        return sorted(plans, key=plans.get)

    def speed_cap(self, c: int) -> tuple[float, float]:
        """(m to the pit entry, m/s allowed there) for a car that has been called in, else (inf, inf)."""
        if self.calls[c] < 0 or self.inside[c]:
            return np.inf, np.inf
        return float((self.lane.entry_s - self.race.sim.s[c]) % self._lap), self.entry_speed

    def before_step(self) -> None:
        """Ask the strategist for every car that nears the entry."""
        race, sim = self.race, self.race.sim
        to_entry = (self.lane.entry_s - sim.s) % self._lap
        near = to_entry < ASK_M
        driving = ~self.own_call & race.running & ~self.inside & np.isnan(race.finish_time) & (race.distance > 0)  # not on the grid
        for c in np.flatnonzero(near & ~self._asked & driving):
            call = self._strategist(self.situation(c), self.model)
            if call.pit:
                self.calls[c] = call.compound
                self.log.append((int(c), int(round(self._laps_at_exit(c))), call))
        self._asked = near
        self.calls[race.trouble.broken_down & ~self.inside] = -1  # it parks beside the road
        for c in np.flatnonzero(race.trouble.must_stop & ~race.trouble.broken_down & near & (to_entry > LATE_M) & driving & (self.calls < 0)):
            self._call_for_repair(c)

    def request(self, c: int) -> None:
        """Come in at the next pit entry for the best tyre for the rest of the race, or not after all."""
        if self.inside[c]:
            return
        if self.calls[c] >= 0:
            self.calls[c] = -1
            return
        tyres = self._ranked_tyres(max(self.situation(c).laps_left, 1)) or [int(self.race.sim.condition.state.compound[c])]
        self.calls[c] = tyres[0]

    def _call_for_repair(self, c: int) -> None:
        left = self.situation(c).laps_left
        if left == 0:  # the flag comes before the stop would pay
            return
        tyres = self._ranked_tyres(left) or [int(self.race.sim.condition.state.compound[c])]
        self.calls[c] = tyres[0]
        self.log.append((int(c), int(round(self._laps_at_exit(c))), Decision(tyres[0], 0.0, "damage")))

    def after_step(self, before: np.ndarray) -> None:
        """`before`: race distance of each car before this step. Takes over, moves and releases cars."""
        race, sim, lane = self.race, self.race.sim, self.lane
        entry = lane.entry_s + np.floor((race.distance - lane.entry_s) / self._lap) * self._lap
        arrived = (self.calls >= 0) & ~self.inside & (before < entry) & (race.distance >= entry) & race.running
        for c in np.flatnonzero(arrived):
            self._take(c, float(race.distance[c] - entry[c]))
        moving = np.flatnonzero(self.inside & ~arrived)
        for c in moving[np.argsort(-self._d[moving])]:  # the car in front first
            self._move(c)

    def situation(self, c: int) -> Situation:
        race, order = self.race, self.race.order
        ahead = np.flatnonzero(order.position == order.position[c] - 1)
        behind = np.flatnonzero(order.position == order.position[c] + 1)
        at_exit = self._laps_at_exit(c)
        compounds = race.sim.condition.state.compound
        other = (int(compounds[ahead[0]]), self._age(ahead[0])) if len(ahead) else None
        return Situation(int(compounds[c]), self._age(c), max(0, race.laps - int(round(at_exit))), self.pit_loss,
                         self.used[c], float(order.gap_ahead_s[c]),
                         float(order.gap_ahead_s[behind[0]]) if len(behind) else np.inf, other, self._water(), self._trend())

    def _laps_at_exit(self, c: int) -> float:
        rest = (self.lane.exit_s - self.race.sim.s[c]) % self._lap
        return float(self.race.distance[c] + rest) / self._lap

    def _age(self, c: int) -> int:
        return max(1, int(round(self._laps_at_exit(c) - self._fitted_at[c])))

    def _water(self) -> float:
        if self._sky is None:
            return 0.0
        there = ~self.race.absent
        return float(np.median(self._sky.depth[there])) if there.any() else 0.0

    def _water_ahead(self, laps) -> np.ndarray:
        """mm of water to expect after so many laps from now, if the rain stays as it is."""
        if self._sky is None:
            return np.zeros(np.shape(laps))
        passes = np.count_nonzero(self.race.running) / self.model.base
        return self._sky.ahead(self._water(), np.asarray(laps) * self.model.base, passes)

    def _trend(self) -> float:
        """mm a lap by which the road gets wetter (+) or drier (-) over the next laps."""
        return float(self._water_ahead(TREND_LAPS) - self._water()) / TREND_LAPS

    def _loss(self, ideal: np.ndarray) -> float:
        """Seconds that a stop costs: the lane at its limit and the standing, less the same road at racing speed."""
        lane, limit, track = self.lane, self.lane.speed_limit, self.race.sim.tracks[0]
        flat = lane.limit_end - lane.limit_start
        away = lane.length - lane.limit_end
        out = (np.sqrt(limit**2 + 2 * PULLING * away) - limit) / PULLING
        into = (self.entry_speed - limit) / BRAKING
        stop = STAND_S + limit / (2 * BRAKING) + limit / (2 * PULLING)  # standing, and slowing down and leaving for it
        beside = (track.s - lane.entry_s) % self._lap < (lane.exit_s - lane.entry_s) % self._lap
        road = (lane.exit_s - lane.entry_s) % self._lap
        return float(into + flat / limit + stop + out - road / np.mean(ideal[beside]) + LOST_OUTSIDE_S)

    def _take(self, c: int, d: float) -> None:
        sim = self.race.sim
        x, y, heading = self.lane.pose_at(d)
        turn = (sim.heading[c] - heading + np.pi) % (2 * np.pi) - np.pi
        self._join[c] = sim.x[c] - x, sim.y[c] - y, turn
        self.inside[c] = sim.held[c] = True
        self._d[c], self._stand[c], self._served[c] = d, 0.0, False

    def _move(self, c: int) -> None:
        race, sim, lane = self.race, self.race.sim, self.lane
        box, d, dt = lane.box_d[self._box(c)], self._d[c], sim.dt
        if not self._served[c] and d >= box - 0.05:
            self._serve(c)
            sim.carry(c, *self._pose(c, d), 0.0)
            return
        v = self._speed(c, d, box, float(np.hypot(sim.v[c], sim.vy[c])))
        new = d + v * dt
        if not self._served[c]:
            new = min(new, box)
        new = min(new, max(d, self._queue_end(c, d)))
        if new >= lane.length:
            if self._blocked(c):
                new = d
            else:
                self._leave(c, v)
                return
        self._d[c] = new
        sim.carry(c, *self._pose(c, new), (new - d) / dt)

    def _speed(self, c: int, d: float, box: float, v: float) -> float:
        lane, limit = self.lane, self.lane.speed_limit
        if d < lane.limit_start:
            allowed = np.sqrt(limit**2 + 2 * BRAKING * (lane.limit_start - d))
        else:
            allowed = limit if d < lane.limit_end else self._exit_speed(c, d)
        if not self._served[c]:
            allowed = min(allowed, np.sqrt(2 * BRAKING * max(box - d, 0.0)) + 0.5)  # creeps the last centimetres
        return float(min(v + PULLING * self.race.sim.dt, allowed))

    def _exit_speed(self, c: int, d: float) -> float:
        """Speed from which the car, on cold tyres and perhaps a wet road, still makes the first corner after the lane."""
        sim, outputs = self.race.sim, self.race.sim.condition.outputs
        grip = min(outputs.grip_front[c], outputs.grip_rear[c], 1.0) * (1.0 if self._sky is None else self._sky.grip[c])
        away = (self._at - float(self.lane.track_s_at(d))) % self._lap
        near = away < EXIT_LOOK_M
        corner = EXIT_SHARE * np.sqrt(grip) * self._ideal[near]
        return float(np.sqrt(corner**2 + 2 * EXIT_BRAKING * grip * away[near]).min())

    def _queue_end(self, c: int, d: float) -> float:
        """How far the car may go for the one in front of it in the lane. Cars in other boxes are out of the way."""
        end = np.inf
        for o in np.flatnonzero(self.inside):
            standing = self._stand[o] > 0 and not self._served[o]
            if o != c and self._d[o] > d and not (standing and self._box(o) != self._box(c)):
                end = min(end, self._d[o] - QUEUE_M)
        return end

    def _box(self, c: int) -> int:
        return c % len(self.lane.box_d)  # the first cars of all teams come first in the field, then the second ones

    def _serve(self, c: int) -> None:
        if self._stand[c] == 0:
            self._repair[c] = 0.0 if self.race.damage is None else self.race.damage.repair(c)
        self._stand[c] += self.race.sim.dt
        if self._stand[c] < STAND_S + self._repair[c]:
            return
        condition = self.race.sim.condition
        self.used[c] = (*self.used[c], int(condition.state.compound[c]))
        condition.pit_stop(c, int(self.calls[c]))
        self._served[c], self._fitted_at[c] = True, round(self._laps_at_exit(c))
        self.stops[c] += 1

    def _pose(self, c: int, d: float) -> tuple[float, float, float]:
        lane = self.lane
        x, y, heading = lane.pose_at(d)
        over = LANE_TO_BOX_M * float(_smooth(1 - abs(d - lane.box_d[self._box(c)]) / BOX_TURN_M)) * lane.side
        left = float(_smooth(1 - d / lane.limit_start))
        dx, dy, turn = left * self._join[c]
        return x - over * np.sin(heading) + dx, y + over * np.cos(heading) + dy, heading + turn

    def _blocked(self, c: int) -> bool:
        sim, lane = self.race.sim, self.lane
        ahead = (sim.s - lane.exit_s + self._lap / 2) % self._lap - self._lap / 2
        x, y, _ = lane.pose_at(lane.length)
        here = sim.tracks[0].project(float(x), float(y), hint_s=lane.exit_s).lateral
        near = (ahead < CLEAR_AHEAD_M) & (ahead > -CLEAR_BEHIND_M) & (np.abs(sim.lateral - here) < CLEAR_SIDE_M)
        near &= ~self.race.absent
        near[c] = False
        return bool(near.any())

    def _leave(self, c: int, v: float) -> None:
        sim = self.race.sim
        sim.carry(c, *(float(a) for a in self.lane.pose_at(self.lane.length)), v)
        self.inside[c] = sim.held[c] = False
        self.calls[c] = -1
