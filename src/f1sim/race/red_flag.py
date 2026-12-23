"""Stopping a race with the red flag, and starting it again from the grid.

[R] FIA 2025 Formula One Sporting Regulations, issue 1 (31 July 2024)
  57.1  when the circuit cannot be driven safely even behind the safety car
  57.2  no passing, the pit exit closes, all cars go slowly to the pit lane; or, with the pit entry closed, to the starting grid,
        where the first to arrive takes pole position. Here it is always the grid: the sim has no queue in the fast lane
  57.3  the order is that of the last moment at which it was known; cars that cannot come back are brought
  57.4  meanwhile tyres may be changed and accident damage repaired; nobody refuels; the clock of the race runs on
  58.4  lapped cars may drive a further lap first, so each gets one lap back
  58.11 a standing start if the road allows it; 58.14 no restart: the race ends
[E] what brings it out (the rules leave that to race control), the speeds, and how long it takes. 58.1 gives at least ten minutes' warning
    before the restart: the race waits WAIT_S instead, and longer only for rain to ease.
Left out: the laps behind the safety car before the restart, the rolling start on a wet road, the result of an earlier lap when a
race is not resumed (the order at the red flag counts), and the queue in the pit lane.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.weather import Sky

from .control import GREEN, VSC, ControlParams, RaceControl

RED, FORMATION = 6, 7       # follow the states of control.py; procedure.py has the second
ROOM_M = 2.6                # a gap this wide lets a car through; less, and the road is blocked [E]
TOGETHER_M = 12.0           # wrecks within this length of road block it together [E]
BLOCKED_S = 3.0             # as long as race control takes for any decision [E]
PILE_UP, PILE_UP_S = 4, 5.0 # so many cars out in this time [E]
HEAVY_MPS = 25.0            # speed lost in one step of 0.05 s, about 50 g, by a car that is then out [E]
FLOOD_MM, DRAINED_MM = 5.0, 4.0     # water on the road: too much, and little enough again [E]
TAKE_M, LAST_MPS = 60.0, 12.0       # from here the car rolls to its place on the grid, from this speed [E]
SLOW_DOWN = 5.0             # m/s^2 on the way to it [E]
WAIT_S, LONGEST_WAIT_S = 10.0, 600.0
BROUGHT_AFTER_S = 240.0     # cars that are not back by then are brought
LEAST_LAPS = 2              # laps left for the leader on the grid that make a restart worth it [E]


def race_control(race, params: ControlParams = ControlParams()) -> RaceControl:
    """Race control as the features of this race want it."""
    if race.realism.formation_lap or race.realism.rolling_restart:
        from .procedure import GrandPrixControl
        return GrandPrixControl(race, params)
    return StoppableControl(race, params) if race.realism.red_flags and params.neutralise else RaceControl(race, params)


class StoppableControl(RaceControl):
    """`stops`: times that the race was stopped. `reason` of the latest one."""

    def __init__(self, race, params: ControlParams = ControlParams()):
        n = race.sim.n_cars
        self.stops, self.reason = 0, ""
        self._sky = next((e for e in race.sim.effects if isinstance(e, Sky)), None)
        self._blocked_for, self._since = 0.0, 0.0
        self._was_out, self._out_at, self._speed = race.out.copy(), np.full(n, -np.inf), race.sim.v.copy()
        self._slot, self._down = np.full(n, -1), np.zeros(n, dtype=np.int64)
        self._parked, self._ready_for = np.zeros(n, dtype=bool), 0.0
        super().__init__(race, params)

    def stop(self, reason: str) -> None:
        """Show the red flag."""
        race, now = self.race, self.race.distance
        order = sorted(np.flatnonzero(race.running), key=lambda c: -now[c])
        self.stops, self.reason = self.stops + 1, reason
        self._say(f"RED FLAG: {reason}")
        if not order or race.laps - race.laps_done[order[0]] - 1 < LEAST_LAPS:
            return self._end()
        self.state, self._since, self._ready_for, self._sc_d = RED, race.t, 0.0, np.nan
        if race.pits is not None:
            race.pits.closed = True
        self._slot[:], self._parked[:], self.exempt[:] = -1, False, False
        self._slot[order] = np.arange(len(order))
        self._down = np.maximum((now[order[0]] - now) // self._lap - 1, 0).astype(np.int64)   # [R] 58.4

    def _end(self) -> None:
        """[R] 58.14, with the order as it is now."""
        race = self.race
        left = race.running & np.isnan(race.finish_time)
        race.flag_laps[left] = np.maximum(race.distance // self._lap, 0)[left]
        gaps = race.order.gap_leader_s
        race.finish_time[left] = race.t + gaps[left]
        self._say("THE RACE WILL NOT BE RESUMED")

    # --- when ----------------------------------------------------------------------------------------------------

    def _why(self) -> str:
        """The reason to stop the race now, or nothing."""
        race, sim = self.race, self.race.sim
        new = race.out & ~self._was_out
        self._out_at[new] = race.t
        heavy = new & (self._speed - np.abs(sim.v) > HEAVY_MPS)
        self._was_out, self._speed = race.out.copy(), np.abs(sim.v)
        self._blocked_for = self._blocked_for + sim.dt if self._blocked() else 0.0
        if not np.isnan(race.finish_time).all():
            return ""
        if heavy.any():
            return "heavy crash"
        if np.count_nonzero(race.t - self._out_at < PILE_UP_S) >= PILE_UP:
            return "several cars out"
        if self._blocked_for >= BLOCKED_S:
            return "track blocked"
        there = self.present
        flood = self._sky is not None and there.any() and np.median(self._sky.depth[there]) > FLOOD_MM
        return "too much water" if flood else ""

    def _blocked(self) -> bool:
        """Whether cars that stand there for good leave no gap to drive through."""
        sim, wrecks = self.race.sim, np.flatnonzero(self.race.out & self.present & (np.abs(self.race.sim.v) < 1.0))
        for c in wrecks:
            near = wrecks[np.abs(self.ahead[c, wrecks]) < TOGETHER_M]
            turned = sim.heading[near] - np.array([sim.tracks[0].pose_at(sim.s[o], 0.0)[2] for o in near])
            half = 0.5 * (sim.car.width * np.abs(np.cos(turned)) + sim.car.length * np.abs(np.sin(turned)))
            order = np.argsort(sim.lateral[near])
            low, high = (sim.lateral[near] - half)[order], np.maximum.accumulate((sim.lateral[near] + half)[order])
            gaps = np.append(low, sim.left[c]) - np.append(-sim.right[c], high)
            if gaps.max() < ROOM_M:
                return True
        return False

    # --- what happens --------------------------------------------------------------------------------------------

    def _direct(self, now: np.ndarray, called: int) -> None:
        if self.state != RED:
            why = self._why() if self.race.realism.red_flags and self.params.neutralise else ""
            if not why:
                return super()._direct(now, called)
            self.stop(why)
        self.timed[:] = False
        if self.state == RED:
            self._bring_back()

    def _instruct(self) -> None:
        if self.state != RED:
            return super()._instruct()
        self.state = VSC                # the same speed and no passing
        super()._instruct()
        self.state = RED
        self._slow_for_places(np.ones(len(self._slot), dtype=bool))

    def _slow_for_places(self, who: np.ndarray) -> None:
        """These cars get slow enough in time to roll to their places on the grid."""
        v, gap = np.maximum(self.race.sim.v, 0.0), np.maximum(self._to_slot() - TAKE_M, 1.0)
        needed = (v**2 - LAST_MPS**2) / (2 * gap)
        self.most_accel = np.where(who & (needed > SLOW_DOWN), np.minimum(self.most_accel, -needed), self.most_accel)
        self.most_accel = np.where(who & (v < LAST_MPS) & (gap <= 1.0), np.maximum(self.most_accel, 0.0), self.most_accel)

    def _to_slot(self) -> np.ndarray:
        """m along the road to each car's place on the grid; inf for cars without one."""
        s = self.race.grid.s[np.maximum(self._slot, 0)]
        return np.where(self._slot >= 0, (s - self.race.sim.s) % self._lap, np.inf)

    def _bring_back(self) -> None:
        race, sim = self.race, self.race.sim
        starts = getattr(race, "starts", None)
        if self._ready_for < 0:                 # the lights are on
            if starts is None or not starts.waiting:
                self._go_green()
            return
        race._standing[:] = 0.0                 # waiting behind a wreck or on the grid is not being stuck
        self._slot[race.out] = -1
        if race.pits is not None:
            race.pits.calls[~race.pits.inside] = -1
        coming = (self._slot >= 0) & ~self._parked & ~(race.pits.inside if race.pits else False)
        late = race.t - self._since > BROUGHT_AFTER_S
        for c in np.flatnonzero(coming & (late | (self._to_slot() < TAKE_M))):
            self._parked[c] = sim.held[c] = True
            if late:
                self._put(c, 0.0, 0.0)
        for c in np.flatnonzero(self._parked & ~race.out):
            self._roll(c)
        if not self._parked[self._slot >= 0].all() or (sim.v[self._parked] > 0).any():
            return
        self._ready_for += sim.dt
        flooded = self._sky is not None and np.median(self._sky.depth[self._parked]) > DRAINED_MM
        if self._ready_for > (LONGEST_WAIT_S if flooded else WAIT_S):
            self._end() if flooded else self._resume(starts)
            if flooded:
                self.state, sim.held[self._parked] = GREEN, False
                if race.pits is not None:
                    race.pits.closed = False

    def _go_green(self) -> None:
        super()._go_green()
        if self.race.pits is not None:
            self.race.pits.closed = False

    def _roll(self, c: int) -> None:
        """One step towards its place, slowing down evenly."""
        gap, dt = self._to_slot()[c], self.race.sim.dt
        gap = 0.0 if gap > self._lap / 2 else gap
        v = min(np.sqrt(2 * gap * LAST_MPS**2 / (2 * TAKE_M)), LAST_MPS)
        move = v * dt if gap > 0.1 else gap
        self._put(c, gap - move, v if gap > 0.1 else 0.0)

    def _put(self, c: int, short: float, v: float) -> None:
        """Car c stands or rolls `short` metres before its place, moving over to its column on the way."""
        sim, grid, k = self.race.sim, self.race.grid, self._slot[c]
        share = min(v * sim.dt / max(short + v * sim.dt, 1e-6), 1.0) if v else 1.0
        lateral = sim.lateral[c] + share * (grid.lateral[k] - sim.lateral[c])
        sim.carry(c, *sim.tracks[0].pose_at((grid.s[k] - short) % self._lap, lateral), v)

    def _resume(self, starts) -> None:
        race, sim = self.race, self.race.sim
        cars = np.flatnonzero(self._parked & ~race.out)
        first = cars[self._slot[cars].argmin()]
        lap = round((race.distance[first] - race.grid.distance[self._slot[first]]) / self._lap)
        for c in cars:
            laps = lap - int(self._down[c])
            more = laps * self._lap + race.grid.distance[self._slot[c]] - race.distance[c]
            sim.travelled[c] += more
            sim.laps[c] = max(int(race.distance[c] // self._lap), 0)
            self._service(c)
        sim.held[cars] = False
        race.order = race._order()
        self._before = race.distance.copy()
        for waits in (race._moved, self._moved, self._decided, self._freed):
            waits[cars] = False
        self._stopped_for[:] = self._trouble_for[:] = self._crawl_for[:] = 0.0
        self._ready_for = -1.0
        self._say("STANDING START")
        if starts is not None:
            starts.begin()

    def _service(self, c: int) -> None:
        """[R] 57.4 b: new tyres, and a new nose if it needs one."""
        race, condition = self.race, self.race.sim.condition
        if race.damage is not None:
            race.damage.repair(c)
        if race.pits is None or condition is None or race.pits.own_call[c]:
            return
        now = int(condition.state.compound[c])
        left = race.laps - max(int(race.distance[c] // self._lap), 0)
        tyres = race.pits._ranked_tyres(left, (*race.pits.used[c], now))
        if race.pits.boxes is not None and tyres:
            available = [k for k in tyres if k in race.pits.boxes.can_fit(c)]
            tyres = available or tyres
        race.pits.used[c] = (*race.pits.used[c], now)
        new = int(tyres[0]) if tyres else now
        condition.pit_stop(c, new)
        if race.pits.boxes and tyres and race.pits.boxes.sets[c, new] > 0:
            race.pits.boxes.sets[c, new] -= 1
        race.pits._fitted_at[c] = race.distance[c] // self._lap
