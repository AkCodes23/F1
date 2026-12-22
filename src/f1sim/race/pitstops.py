"""Pit stops in a Race: who stops when, the drive through the pit lane, and fresh tyres.

`decide` (strategy.py) is asked once a lap, shortly before the pit entry. A car that stops leaves the physics at the
entry and is moved along the lane: braking to the limit, to its box, standing, and back to the exit. Cars in the lane
do not touch or tow the cars on the circuit. The lane is the real one on current layouts (pitlane.py).
A flat tyre or a broken nose (the effect Damage) brings a car in at once, whatever the strategist says.

`boxes` (pit_box.py, None without Realism.pit_crew) adds crews that differ, faults, releases, team mates, sets and a record.

[R] published, [M] measured, [E] estimate.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from f1sim.car.condition_params import HARD, MEDIUM, SOFT
from f1sim.sim.batch import cached_profile
from f1sim.sim.weather import Sky

from .pitlane import LANE_TO_BOX_M, _smooth, pit_lane
from .rejoin import PitWall
from .strategy import SUITS_BETTER, Decision, Situation, StintModel, best_plan, decide
from .teams import team_of

STAND_S = 2.5            # s in the box [E], a normal modern stop
BRAKING, PULLING = 35.0, 10.0  # m/s^2 on the way to the limit line and out of the lane [E]
# m/s^2 to and from the box [M]: in 37 real stops (OpenF1) slowing down, steering in and pulling away cost 2.9 s (median;
# 80 % of them 2.5 to 3.4 s) besides the standing. Equal values for both are an assumption; the sum is what was measured.
BOX_BRAKING = BOX_PULLING = 7.6
BEND_GRIP = 15.0         # m/s^2 sideways in the bends of the lane [E]
BEND_OVER_M = 5.0        # standard deviation over which a car rounds off the bends, with a sample every metre [E]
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
        self._cap = self._speed_caps()
        self.entry_speed = float(self._cap[0])
        self.pit_loss = self._loss(ideal)
        self.neutral_share = np.ones(n)  # speed share under VSC/SC, updated by RaceControl [P]
        self.boxes = None
        self.closed = False
        self.inside, self.calls = np.zeros(n, dtype=bool), np.full(n, -1)
        self.stops, self.used = np.zeros(n, dtype=np.int64), [() for _ in range(n)]
        self.log: list[tuple[int, int, Decision]] = []  # (car, laps done at the stop, why)
        self._d, self._stand, self._served = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        self.own_call = np.zeros(n, dtype=bool)  # a person drives and says when to stop, with `request`
        self._repair = np.zeros(n)  # s that a stop takes longer
        self.stand = lambda c: STAND_S  # s that car c stands; slow_stops.py draws it
        self._fitted_at, self._asked = np.zeros(n), np.zeros(n, dtype=bool)
        self._join = np.zeros((n, 3))  # from the lane to where the car left the road; fades out along the entry
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)
        self.wall = PitWall(self)

    def choose_start_tyres(self, laps: int) -> list[int]:
        """Compound per car: the one the best plan starts on, and the next best for some."""
        ranked = self._ranked_tyres(laps) or [MEDIUM]
        return [ranked[min(len(ranked) - 1, c % OTHER_PLAN_EVERY == OTHER_PLAN_EVERY - 1)] for c in range(len(self.used))]

    def _ranked_tyres(self, laps: int, used: tuple[int, ...] = ()) -> list[int]:
        """Compounds to start so many laps on, the fastest plan first. `used`: raced before."""
        water = self._water_ahead(np.arange(laps) + 0.5)  # half-way round each lap
        choices = (SOFT, MEDIUM, HARD) if not water.any() else range(5)
        plans = {}
        for kind in choices:
            try:
                plan = best_plan(self.model, laps, self.pit_loss, compound=kind, used=used, water=water, at_once=False,
                                 max_laps=self.wall.max_age)
                plans[kind] = round(plan.time, 6)  # two plans may differ only in their order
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
        if self.closed:
            return
        race, sim = self.race, self.race.sim
        to_entry = (self.lane.entry_s - sim.s) % self._lap
        near = to_entry < ASK_M
        driving = ~self.own_call & race.running & ~self.inside & np.isnan(race.finish_time) & (race.distance > 0)  # not on the grid
        for c in np.flatnonzero(near & ~self._asked & driving):
            call = self._strategist(self.situation(c), self.model)
            if call.pit and self.wall.been_in(c) and call.reason != SUITS_BETTER and np.isfinite(call.gain):
                call = Decision(None, call.gain, "it has stopped in this slow-down already", getattr(call, "to_come", 0))
            self.wall.noted(c, call)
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
        self.calls[c] = self._best_tyre(c, max(self.situation(c).laps_left, 1))

    def _best_tyre(self, c: int, laps: int) -> int:
        """For the rest of the race, of those that the team still has."""
        now = int(self.race.sim.condition.state.compound[c])
        tyres = self._ranked_tyres(laps, (*self.used[c], now)) or [now]
        left = tyres if self.boxes is None else [k for k in tyres if k in self.boxes.can_fit(c)]
        return (left or tyres)[0]

    def _call_for_repair(self, c: int) -> None:
        left = self.situation(c).laps_left
        if left == 0:  # the flag comes before the stop would pay
            return
        self.calls[c] = self._best_tyre(c, left)
        self.log.append((int(c), int(round(self._laps_at_exit(c))), Decision(int(self.calls[c]), 0.0, "damage")))

    def after_step(self, before: np.ndarray) -> None:
        """`before`: race distance of each car before this step. Takes over, moves and releases cars."""
        race, sim, lane = self.race, self.race.sim, self.lane
        self.wall.update(race.distance - before)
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
        left = max(0, race.laps - int(round(at_exit)))
        usual, extra = self.pit_loss, 0.0
        if self.boxes:
            usual += self.boxes.crew_loss(c)
            extra = self.boxes.extra_loss(c) - self.boxes.crew_loss(c)
        now, later = self.wall.costs(c, max(usual, 0.0), extra, left)
        return Situation(int(compounds[c]), self._age(c), left, now, self.used[c], float(order.gap_ahead_s[c]),
                         float(order.gap_ahead_s[behind[0]]) if len(behind) else np.inf, other, self._water(), self._trend(),
                         can_fit=None if self.boxes is None else self.boxes.can_fit(c), pit_loss_later=later,
                         sets=None if self.boxes is None else self.boxes.sets_left(c), max_age=self.wall.max_age,
                         spared=float(self.wall.spared[c]), slow_laps=self.wall.slow_laps(float(self.neutral_share[c])))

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

    def _speed_caps(self) -> np.ndarray:
        """Highest speed at every sample of the lane: its bends, the limit, and room to brake for what follows."""
        lane = self.lane
        bend = np.abs(gaussian_filter1d(np.gradient(lane.heading, lane.d), BEND_OVER_M, mode="nearest"))
        cap = np.sqrt(BEND_GRIP / np.maximum(bend, 1e-6))
        cap = np.minimum(cap, self._ideal.max())
        cap[(lane.d >= lane.limit_start) & (lane.d <= lane.limit_end)] = lane.speed_limit
        cap[0] = min(cap[0], np.interp(lane.entry_s, self._at, self._ideal, period=self._lap))
        for k in range(len(cap) - 2, -1, -1):
            slowing = BRAKING if lane.d[k] < lane.limit_end else EXIT_BRAKING
            cap[k] = min(cap[k], np.sqrt(cap[k + 1] ** 2 + 2 * slowing * (lane.d[k + 1] - lane.d[k])))
        return cap

    def _loss(self, ideal: np.ndarray) -> float:
        """Seconds that a stop costs: the drive through the lane with the standing, less the same road at racing speed."""
        lane, track = self.lane, self.race.sim.tracks[0]
        step = np.diff(lane.d)
        allowed = np.minimum(self._cap, self._exit_caps(lane.d, 1.0))
        box = lane.box_d[len(lane.box_d) // 2]
        before = lane.d < box
        allowed = np.where(before, np.minimum(allowed, np.sqrt(2 * BOX_BRAKING * np.maximum(box - lane.d, 0.0)) + 0.5), allowed)
        v = allowed.copy()
        v[np.argmin(before)] = 0.0
        for k in range(1, len(v)):
            pulling = BOX_PULLING if lane.d[k] < lane.limit_end else PULLING
            v[k] = min(v[k], np.sqrt(v[k - 1] ** 2 + 2 * pulling * step[k - 1]))
        inside = float((2 * step / np.maximum(v[1:] + v[:-1], 0.5)).sum())
        road = (lane.exit_s - lane.entry_s) % self._lap
        beside = (track.s - lane.entry_s) % self._lap < road
        self.road_time = road * float(np.mean(1 / ideal[beside]))
        return inside + STAND_S - self.road_time + LOST_OUTSIDE_S

    def _take(self, c: int, d: float) -> None:
        sim = self.race.sim
        x, y, heading = self.lane.pose_at(d)
        turn = (sim.heading[c] - heading + np.pi) % (2 * np.pi) - np.pi
        self._join[c] = sim.x[c] - x, sim.y[c] - y, turn
        self.inside[c] = sim.held[c] = True
        self._d[c], self._stand[c], self._served[c] = d, 0.0, False
        if self.boxes:
            self.boxes.enter(c)

    def _move(self, c: int) -> None:
        race, sim, lane = self.race, self.race.sim, self.lane
        box, d, dt = lane.box_d[self._box(c)], self._d[c], sim.dt
        if not self._served[c] and d >= box - 0.05:
            self._serve(c)
            self._carry(c, d, 0.0)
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
        if self.boxes:
            self.boxes.move(c, new)
        self._carry(c, new, (new - d) / dt)

    def _carry(self, c: int, d: float, v: float) -> None:
        """Put the car at `d` in the lane, with the place on the circuit that the lane has there.

        The nearest road will not do: where the lane cuts a corner it jumps, and with it the car's race distance.
        """
        sim = self.race.sim
        sim.carry(c, *self._pose(c, d), v)
        short = (float(self.lane.track_s_at(d)) - sim.s[c] + self._lap / 2) % self._lap - self._lap / 2
        sim.s[c] = (sim.s[c] + short) % self._lap
        sim.travelled[c] += short

    def _speed(self, c: int, d: float, box: float, v: float) -> float:
        lane, limit = self.lane, self.lane.speed_limit
        allowed = min(np.interp(d, lane.d, self._cap), limit if lane.limit_start <= d <= lane.limit_end else np.inf)
        if self.boxes:
            allowed += self.boxes.over[c]
        if d > lane.limit_end:
            allowed = min(allowed, self._exit_speed(c, d))
        if not self._served[c]:
            allowed = min(allowed, np.sqrt(2 * BOX_BRAKING * max(box - d, 0.0)) + 0.5)  # creeps the last centimetres
        pulling = BOX_PULLING if d < lane.limit_end else PULLING
        return float(min(v + pulling * self.race.sim.dt, allowed))

    def _exit_speed(self, c: int, d: float) -> float:
        """Speed from which the car, on cold tyres and perhaps a wet road, still makes the first corner after the lane."""
        sim, outputs = self.race.sim, self.race.sim.condition.outputs
        grip = min(outputs.grip_front[c], outputs.grip_rear[c], 1.0) * (1.0 if self._sky is None else self._sky.grip[c])
        return float(self._exit_caps(np.array([d]), grip)[0])

    def _exit_caps(self, d: np.ndarray, grip: float) -> np.ndarray:
        """The same for places along the lane. The road counts from the end of the lane: what it cuts off is not driven."""
        away = (self._at - self.lane.exit_s) % self._lap
        near = away < EXIT_LOOK_M
        corner = EXIT_SHARE * np.sqrt(grip) * self._ideal[near]
        rest = (self.lane.length - d)[:, None] + away[near]
        return np.sqrt(corner**2 + 2 * EXIT_BRAKING * grip * rest).min(axis=1)

    def _queue_end(self, c: int, d: float) -> float:
        """How far the car may go for the one in front of it in the lane. Cars in other boxes are out of the way."""
        end = np.inf
        for o in np.flatnonzero(self.inside):
            standing = self._stand[o] > 0 and not self._served[o]
            if o != c and self._d[o] > d and not (standing and self._box(o) != self._box(c)):
                end = min(end, self._d[o] - QUEUE_M)
        return end

    def _box(self, c: int) -> int:
        return team_of(c, self.race.sim.n_cars) % len(self.lane.box_d)

    def _serve(self, c: int) -> None:
        if self._stand[c] == 0:
            total, nose = self.stand(c), 0.0 if self.race.damage is None else self.race.damage.repair(c)
            self._repair[c] = total - STAND_S + nose
            if self.boxes:
                self.boxes.start(c, total, nose)
        self._stand[c] += self.race.sim.dt
        if self._stand[c] < STAND_S + self._repair[c]:
            return
        if self.boxes and not self.boxes.may_go(c):
            return
        condition = self.race.sim.condition
        if self.boxes:
            self.boxes.leave_box(c, int(condition.state.compound[c]), int(self.calls[c]))
        self.used[c] = (*self.used[c], int(condition.state.compound[c]))
        condition.pit_stop(c, int(self.calls[c]))
        self._served[c], self._fitted_at[c] = True, round(self._laps_at_exit(c))
        self.stops[c] += 1
        self.wall.served(c)

    def _pose(self, c: int, d: float) -> tuple[float, float, float]:
        lane = self.lane
        x, y, heading = lane.pose_at(d)
        over = LANE_TO_BOX_M * float(_smooth(1 - abs(d - lane.box_d[self._box(c)]) / BOX_TURN_M)) * lane.garage_side
        left = float(_smooth(1 - d / lane.fade))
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
