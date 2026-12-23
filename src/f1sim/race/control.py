"""Race control: marshal sectors with flags, virtual and full safety car, restart, and the stewards (penalties.py).

    control = RaceControl(race); drivers = ObedientDrivers(race, control)
    race.step(drivers.act()); control.update()      # once after every step

For each car: `speed_limit` (m/s, inf when free), `most_accel` (m/s^2 that keeps to it and to the car ahead),
`no_passing`, `passable` (cars in trouble, which may always be passed) and `blue`. Without an incident nothing in the
race is touched.

[R] published, [E] estimate. Numbers: FIA 2026 F1 Regulations, Section B (Sporting), issue 07, 25 June 2026.
  B5.12.1  VSC: double yellow is needed and people may be in danger, but not enough for the safety car
  B5.12.2  VSC: stay above a minimum time in every sector; no passing
  B5.12.4  "VSC ENDING", and 10 to 15 s later green
  B5.13.1  safety car: people in immediate danger on or near the track; it joins wherever the leader is
  B5.13.2  minimum time until the second crossing of the first safety car line; at most ten car lengths between cars;
           no passing until each car crosses the Line after the safety car has gone in
  B5.13.4  cars between it and the leader pass it; lapped cars may pass once, when it is safe
  B5.13.5  it stays until everyone is queued, or goes in at the end of the lap after lapped cars were let past
  B5.13.6  "IN THIS LAP"; B5.13.8 in the last lap it goes in at the end and nobody passes before the Line
  B7.2.2c  Overtake, here DRS, works again when all cars have crossed the Line after the safety car went in. For the
           VSC there is no such rule: DRS is off until it is green [E]
  B1.8.4   yellow: slow down; double yellow: significantly. How much is [E]
Which incident brings out what, how long marshals need, all speeds and the moment of blue flags are [E]: the rules
leave them to the Race Director. The safety car is a position and a speed, not a vehicle that can be hit. The first
safety car line and its way in and out are the entry and exit of the approximate pit lane (pitlane.py).
Left out: red flags, double yellows for debris, the safety car leading through the pit lane, a closed pit exit, a
standing restart, low visibility (20 car lengths), passing the safety car itself, penalties for ignoring blue flags.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from operator import attrgetter

import numpy as np

from f1sim.sim.batch import cached_profile
from f1sim.sim.dynamics import FORCE

from .drivers import NEARLY_M, RaceDrivers
from .grid import CAR_LENGTH_M
from .penalties import Penalties, Stewards, control_channels
from .pitlane import pit_lane

GREEN, VSC, VSC_ENDING, SAFETY_CAR, SC_ENDING, RESTART = range(6)
NOTHING, VIRTUAL, FULL = range(3)  # what an incident brings out
QUEUE_M = 10 * CAR_LENGTH_M        # [R] B5.13.2b


@dataclass(frozen=True)
class ControlParams:
    """All [E] except vsc_ending_s [R]. Shares are of the speed of the ideal lap."""
    sectors: int = 20
    yellow_share: float = 0.9
    double_share: float = 0.6
    vsc_share: float = 0.7         # a lap about 40% longer; also until a car has crossed the safety car line twice
    catch_share: float = 0.85      # after that, until the car has joined the queue
    sc_share: float = 0.62         # the safety car with the leader behind it...
    sc_wait_share: float = 0.35    # ...and before
    slow_mps: float = 5.0          # slower than this a car is in trouble...
    slow_s: float = 1.0            # ...after this long
    wide_m: float = 3.0            # so is a car with its middle this far outside the white line
    near_m: float = 4.0            # a wreck up to here is "on or near the track": safety car
    vsc_within_m: float = 20.0     # up to here virtual safety car, further away only a yellow flag
    react_s: float = 3.0           # from a stopped car to the decision
    recover_sc_s: float = 90.0     # marshals at work
    recover_vsc_s: float = 45.0
    warn_m: float = 150.0          # an incident this soon after a sector starts is also flagged in the one before
    vsc_ending_s: float = 12.0
    longest_wait_s: float = 300.0  # for stragglers to join the queue
    blue_s: float = 1.2
    neutralise: bool = True        # False: yellow flags only, never a virtual or full safety car

    def __post_init__(self):
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "neutralise"}
        if not all(np.isfinite(v) and v > 0 for v in values.values()) or self.sectors != int(self.sectors):
            raise ValueError("all values must be above zero, and the sectors a whole number")
        if any(v > 1 for name, v in values.items() if name.endswith("share")):
            raise ValueError("shares of the ideal speed cannot be above 1")
        if not 10 <= self.vsc_ending_s <= 15:
            raise ValueError("vsc_ending_s must be 10 to 15 s")
        if not self.sc_wait_share <= self.sc_share < self.vsc_share or self.near_m > self.vsc_within_m:
            raise ValueError("the safety car must be slower than the cars, and near_m not above vsc_within_m")


FOLLOW_M, FOLLOW_S, FOLLOW_MOST_M = 8.0, 0.6, 40.0  # gap wanted in the queue, nose to tail [E]
CLOSE_M, CLOSE_S = 4.0, 0.3  # the same under a local yellow flag and at the restart [E]
CATCH_BRAKING = 6.0          # m/s^2 planned to slow down behind a car or for a sector [E]
KEEP_SPEED, KEEP_GAP = 1.5, 0.5     # 1/s: how firmly speed and gap are corrected [E]
GENTLE = 12.0                # m/s^2 on top of what the road needs, to get down to a limit; more only behind a car [E]
USABLE = 0.8                 # share of the grip that the bend leaves free to brake with [E]
MARGIN, RECOVER, SPARE_S = 0.97, 0.85, 0.2  # share of the limit to drive at; less until this far above the minimum time
SC_ACCEL = 12.0              # m/s^2
SC_AHEAD_M, NOTICE_M = 200.0, 300.0  # it joins this far before the leader, and announces going in this far ahead [E]
CRAWL_SHARE, CRAWL_S = 0.5, 5.0      # of the limit, for this long with a free road: an obvious problem [E]


class RaceControl:
    """`state`, `flags` (0 green, 1 yellow, 2 double, per sector), `safety_car_s` (nan when in), `messages`, `log`."""

    def __init__(self, race, params: ControlParams = ControlParams()):
        sim, n = race.sim, race.sim.n_cars
        self.race, self.params, self.state = race, params, GREEN
        self._lap, self.ideal = sim.tracks[0].length, cached_profile(sim.names[0], sim.car)
        step = self._lap / len(self.ideal)
        self._ideal_accel = self.ideal * (np.roll(self.ideal, -1) - np.roll(self.ideal, 1)) / (2 * step)
        self._sector_m = self._lap / params.sectors
        self._starts = np.searchsorted(sim.tracks[0].s, self._sector_m * np.arange(params.sectors))
        self._closing = CATCH_BRAKING                    # m/s^2 planned to slow down behind a car
        self.yellow_share = np.array([np.inf, params.yellow_share, params.double_share])
        self.flags, self.flag_age = np.zeros(params.sectors, dtype=np.int64), np.zeros(params.sectors)
        self._in_s, self._out_s = _ways(sim.tracks[0])
        self._recovery = np.array([0.0, params.recover_vsc_s, params.recover_sc_s])
        self.messages: list[tuple[float, str]] = []
        self._per_car(n)
        self._sc_d, self._sc_v, self._in_at, self._green_at = np.nan, 0.0, np.inf, np.inf
        self._caught, self._let_past, self.vsc_over, self._clear_for = False, False, False, 0.0
        self._before = race.distance.copy()
        self._look()
        self.penalties = Penalties(race)
        self._stewards = Stewards(self, self.penalties)

    def _per_car(self, n: int) -> None:
        no = lambda: np.zeros(n, dtype=bool)
        self.speed_limit, self.most_accel, self.neutral_share = (np.full(n, np.inf) for _ in range(3))
        self.no_passing, self.passable, self.blue, self.timed, self.exempt = no(), no(), no(), no(), no()
        self._moved, self._decided, self._joined, self._freed = no(), no(), no(), no()
        self._stopped_for, self._trouble_for, self._crawl_for = np.zeros(n), np.zeros(n), np.zeros(n)
        self._open_until, self._kind = np.full(n, -np.inf), np.zeros(n, dtype=np.int64)
        self._place, self._beyond = np.zeros(n), np.zeros(n)
        self._line1 = np.zeros(n)  # crossings of the first safety car line since it came out

    def update(self) -> None:
        """Call once after every race.step."""
        now = self.race.distance
        self._look()
        called = self._watch()
        self._direct(now, called)
        self._instruct()
        self._stewards.update(now - self._before)
        if self.race.pits is not None and self.race.pits.boxes:
            self.race.pits.boxes.report(self)
        self.penalties.serve(self.neutral)
        if self.neutral:  # the race reads `eligible` in its next step; afterwards a car has to earn it again
            self.race.eligible[:] = self.race._lines.eligible[:] = False
        self._before = now

    neutral = property(lambda self: self.state != GREEN, doc="under a virtual or full safety car, or at the restart")
    safety_car_s = property(lambda self: float(self._sc_d % self._lap), doc="its place along the lap, nan when it is in")

    def _look(self) -> None:
        """Who is where. `ahead`[me, other] is the way to the other car along the road, negative behind."""
        race, sim = self.race, self.race.sim
        self.present = ~race.absent
        self.sector = np.minimum((sim.s / self._sector_m).astype(np.int64), self.params.sectors - 1)
        self.ahead = (sim.s - sim.s[:, None] + self._lap / 2) % self._lap - self._lap / 2
        laps_more = race.distance - race.distance[:, None] > self._lap / 2
        near = -self.ahead < self.params.blue_s * np.maximum(np.abs(sim.v), 1.0)
        racing = self.present & race.running & np.isnan(race.finish_time)
        self.blue = ((self.ahead < 0) & laps_more & near & racing).any(axis=1) & racing & (self.state == GREEN)

    def _say(self, text: str) -> None:
        self.messages.append((self.race.t, text))

    def _watch(self) -> int:
        """Set the flags. Returns what new incidents call for."""
        race, sim, p = self.race, self.race.sim, self.params
        v = np.abs(sim.v)
        self._moved |= v > p.slow_mps
        racing = self.present & np.isnan(race.finish_time)
        slow = self._moved & racing & (v < p.slow_mps)
        self._stopped_for = np.where(slow, self._stopped_for + sim.dt, 0.0)
        beyond = np.maximum(sim.lateral - sim.left, -sim.lateral - sim.right)
        self._place = np.where(self.present, sim.s, self._place)
        self._beyond = np.where(self.present, beyond, self._beyond)
        stopped = race.out & np.isnan(race.finish_time) | (self._stopped_for >= p.slow_s)
        self._trouble_for = np.where(stopped, self._trouble_for + sim.dt, 0.0)
        new = stopped & ~self._decided & (self._trouble_for >= p.react_s) & ((v < p.slow_mps) | race.cleared)
        self._kind = np.where(new, np.select([self._beyond <= p.near_m, self._beyond <= p.vsc_within_m],
                                             [FULL, VIRTUAL], NOTHING), self._kind)
        self._open_until = np.where(new, race.t + self._recovery[self._kind], self._open_until)
        self._decided = (self._decided | new) & stopped  # a car that drives on is no incident any more
        self._open = self._decided & (race.t < self._open_until)
        here = stopped & ~race.cleared
        trouble = here | racing & (beyond > p.wide_m)
        self.passable = race.out | race.stranded | trouble | (self._crawl_for > CRAWL_S)
        self._flag(np.where(here & (self._beyond <= p.near_m) | self._open & (self._kind > 0), 2, trouble))
        return int(self._kind[new].max(initial=0)) if p.neutralise else NOTHING

    def _flag(self, level: np.ndarray) -> None:
        flags = np.zeros_like(self.flags)
        for place in (self._place, self._place - self.params.warn_m):
            np.maximum.at(flags, (place % self._lap / self._sector_m).astype(np.int64) % len(flags), level)
        self.flag_age = np.where((flags > 0) & (self.flags > 0), self.flag_age + self.race.sim.dt, 0.0)
        self.flags = flags

    def _direct(self, now: np.ndarray, called: int) -> None:
        race = self.race
        ended = not np.isnan(race.finish_time).all()
        self._clear_for = 0.0 if self._open.any() else self._clear_for + race.sim.dt
        if called == FULL and not ended:
            self._send_safety_car(now)
        elif called == VIRTUAL and not ended and self.state in (GREEN, VSC_ENDING, RESTART):
            self.state = VSC
            self._say("VSC DEPLOYED")
        if self.state == VSC and not self._open.any():
            self.state, self._green_at = VSC_ENDING, race.t + self.params.vsc_ending_s
            self._say("VSC ENDING")
        elif self.state == VSC_ENDING and race.t >= self._green_at:
            self._go_green()
        elif self.state in (SAFETY_CAR, SC_ENDING):
            self._lead(now, ended)
        elif self.state == RESTART:
            self._freed |= np.floor(now / self._lap) > np.floor(self._before / self._lap)
            if (self._freed | ~race.running).all():
                self._go_green()
        self.vsc_over = self.state in (VSC, VSC_ENDING) or self.state == GREEN and self.vsc_over
        crossed = np.floor((now - self._in_s) / self._lap) > np.floor((self._before - self._in_s) / self._lap)
        self._line1 += crossed
        early = self.state in (VSC, VSC_ENDING) or (self.state in (SAFETY_CAR, SC_ENDING)) & (self._line1 < 2)
        self.timed = np.isnan(race.finish_time) & early

    def _go_green(self) -> None:
        self.state = GREEN
        self._crawl_for[:] = 0.0
        self._say("GREEN")

    def _send_safety_car(self, now: np.ndarray) -> None:
        if self.state in (SAFETY_CAR, SC_ENDING):  # it is out already and stays for the new incident
            self.state, self._in_at = SAFETY_CAR, np.inf
            return
        leader = now[self.race.running].max(initial=0.0) + SC_AHEAD_M
        self._sc_d = leader + (self._out_s - leader) % self._lap
        self._sc_v = self.params.sc_wait_share * self._ideal_at(self._sc_d)
        self._in_at, self._caught, self._let_past, self.state = np.inf, False, False, SAFETY_CAR
        self._joined[:] = self.exempt[:] = False
        self._line1[:] = 0
        self._say("SAFETY CAR DEPLOYED")

    def _ideal_at(self, distance: float) -> float:
        return float(self.ideal[int(distance % self._lap / self._lap * len(self.ideal)) % len(self.ideal)])

    def _lead(self, now: np.ndarray, ended: bool) -> None:
        """Move the safety car, let cars past, and decide when it goes in."""
        race, p, dt = self.race, self.params, self.race.sim.dt
        if ended or not race.running.any():
            return self._bring_in()
        wanted = (p.sc_share if self._caught else p.sc_wait_share) * self._ideal_at(self._sc_d)
        self._sc_v += np.clip(wanted - self._sc_v, -SC_ACCEL * dt, SC_ACCEL * dt)
        self._sc_d += self._sc_v * dt
        self._to_sc = (self._sc_d - race.sim.s) % self._lap
        first = int(np.where(race.running, now, -np.inf).argmax())
        self._caught |= bool(self._to_sc[first] <= QUEUE_M)
        self.exempt &= (self._to_sc < self._lap / 2) & race.running  # past it: round to the end of the queue
        if self._caught:
            self._queue()
        self._plan_return(now, first)
        if self._sc_d >= self._in_at:
            self._bring_in()
        elif self.state == SAFETY_CAR and self._sc_d > self._in_at - self._lap:
            self.state = SC_ENDING
            self._say("SAFETY CAR IN THIS LAP")

    def _queue(self) -> None:
        """A car has joined once it is within ten car lengths of a car that has, or of the safety car."""
        order = np.argsort(self._to_sc, kind="stable")
        order = order[self.present[order] & ~self.passable[order]]
        close = np.diff(self._to_sc[order], prepend=0.0) <= QUEUE_M
        self._joined[order] = np.logical_and.accumulate(close | self._joined[order])

    def _plan_return(self, now: np.ndarray, first: int) -> None:
        race = self.race
        last_lap = race.laps_done[first] >= race.laps - 1
        next_entry = lambda d: d + (self._in_s - d) % self._lap
        if last_lap:
            self._in_at = min(self._in_at, next_entry(self._sc_d))
        if np.isfinite(self._in_at) or self._open.any():
            return
        queued = self._caught and (self._joined | ~self.present | self.passable).all()
        if not queued and self._clear_for < self.params.longest_wait_s:
            return
        lapped = (now[first] - now > self._lap) & race.running & self.present
        if lapped.any() and not self._let_past:
            self.exempt, self._let_past = lapped, True
            self._in_at = next_entry(self._sc_d) + self._lap  # the end of the following lap
            self._say("LAPPED CARS MAY NOW OVERTAKE")
        else:
            self._in_at = next_entry(self._sc_d + NOTICE_M)

    def _bring_in(self) -> None:
        self.state, self._sc_d = RESTART, np.nan
        self.exempt[:] = False
        self._freed = ~np.isnan(self.race.finish_time)

    def _instruct(self) -> None:
        """Speed limit, highest acceleration and whether passing is allowed, per car."""
        if not self.neutral and not self.flags.any():
            self.speed_limit[:] = self.most_accel[:] = self.neutral_share[:] = np.inf
            self.no_passing[:] = False
            if self.race.pits is not None:
                self.race.pits.neutral_share[:] = 1.0
            return
        sim, p = self.race.sim, self.params
        following = (self.sector + 1) % p.sectors
        to_next = (self._sector_m * (self.sector + 1) - sim.s) % self._lap
        self.neutral_share = np.full(sim.n_cars, np.inf)
        if self.state in (VSC, VSC_ENDING):
            self.neutral_share[:] = p.vsc_share
        elif self.state in (SAFETY_CAR, SC_ENDING):
            self.neutral_share = np.where(self.timed, p.vsc_share, p.catch_share)
        if self.race.pits is not None:
            sc_pit = np.where(self.timed, p.vsc_share, p.sc_share) if self.state in (SAFETY_CAR, SC_ENDING) else self.neutral_share
            self.race.pits.neutral_share = np.where(np.isfinite(sc_pit), sc_pit, 1.0)
        share = np.minimum(self.neutral_share, self.yellow_share[self.flags[self.sector]])
        self.speed_limit = share * self.ideal[sim.near]
        soon = (self.flags[following] > 0) & (to_next < 2 * CLOSE_S * np.abs(sim.v))
        flagged = (self.flags[self.sector] > 0) | soon
        held_back = self.neutral & ~self.exempt & ~(self._freed & (self.state == RESTART))
        self.no_passing = held_back | flagged
        at_next = np.minimum(self.neutral_share, self.yellow_share[self.flags[following]])
        at_next = at_next * self.ideal[self._starts[following]]
        self._limit_accel(share, np.sqrt((MARGIN * at_next)**2 + 2 * CATCH_BRAKING * to_next))

    def _limit_accel(self, share: np.ndarray, before_next: np.ndarray) -> None:
        """`before_next`: speed from which a car can still slow down for the next sector."""
        sim = self.race.sim
        careful = np.where(self.timed & (self._stewards.delta < SPARE_S), RECOVER, 1.0)
        own = MARGIN * careful * self.speed_limit
        behind, its_accel, gap = self._behind_car()
        target = np.minimum(np.minimum(own, before_next), behind)
        planned = np.where(np.isfinite(share), share, 0.0)**2 * self._ideal_accel[sim.near]
        planned = np.where(target == own, planned, np.where(target == behind, np.minimum(its_accel, 0.0), 0.0))
        hardest = np.where(target == behind, np.inf, GENTLE + np.maximum(-planned, 0.0))
        self.most_accel = np.maximum(planned + KEEP_SPEED * (target - sim.v), -np.minimum(hardest, self._brakes()))
        crawling = self.present & (sim.v < CRAWL_SHARE * self.speed_limit) & np.isfinite(self.speed_limit) & (gap > QUEUE_M)
        self._crawl_for = np.where(crawling, self._crawl_for + sim.dt, 0.0)

    def _brakes(self) -> np.ndarray:
        """m/s^2 that a car can brake with and still make the bend it is in: a flag may come out in mid-corner."""
        sim = self.race.sim
        v, worn = np.maximum(sim.v, 1.0), 1.0
        if sim.condition is not None:
            worn = np.minimum(sim.condition.outputs.grip_front, sim.condition.outputs.grip_rear)
        used = np.abs(sim.force[:, FORCE["ay"]]) / (worn * sim.car.grip(v))
        return USABLE * worn * sim.car._at("stop", v) * np.sqrt(np.clip(1 - used**2, 0.0, 1.0))

    def _behind_car(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(speed that keeps the gap, acceleration of, metres to) the car ahead on the road, or the safety car."""
        sim, cars = self.race.sim, np.arange(self.race.sim.n_cars)
        way = self.ahead % self._lap
        counts = self.present & ~self.passable & ~(self.exempt[:, None] & ~self.exempt)
        way = np.where(counts & (cars != cars[:, None]), way, np.inf)
        front = way.argmin(axis=1)
        gap, speed, accel = way[cars, front], sim.v[front], sim.force[front, FORCE["ax"]]
        if np.isfinite(self._sc_d):
            distance = np.where(self.race.running, self.race.distance, -np.inf)
            leads = (self._to_sc < gap) & ~self.exempt & (self._caught | (cars == distance.argmax()))
            gap, speed, accel = (np.where(leads, a, b) for a, b in ((self._to_sc, gap), (self._sc_v, speed), (0.0, accel)))
        v = np.maximum(sim.v, 0.0)
        queue = self.state not in (GREEN, RESTART)
        wanted = self._queue_gap(v, speed) if queue else CLOSE_M + CLOSE_S * v
        spare = gap - CAR_LENGTH_M - wanted
        keeps = np.where(spare > 0, np.sqrt(speed**2 + 2 * self._closing * np.maximum(spare, 0.0)), speed + KEEP_GAP * spare)
        return np.where(self.no_passing | self.exempt, np.maximum(keeps, 0.0), np.inf), accel, gap

    def _queue_gap(self, v: np.ndarray, front_v: np.ndarray) -> np.ndarray:
        """Metres wanted between a car at `v` and the one in front of it."""
        return np.minimum(FOLLOW_M + FOLLOW_S * v, FOLLOW_MOST_M)

    def give(self, c: int, kind: str, reason: str) -> None:
        self.penalties.give(c, kind, reason)

    log = property(attrgetter("penalties.log"), doc="Entries (time, car, reason, penalty); no penalty: a warning")
    time_penalty = property(attrgetter("penalties.time_penalty"), doc="s added to the finishing time unless served")
    warnings = property(attrgetter("_stewards.strikes"), doc="times off the track")

    @property
    def finish_time(self) -> np.ndarray:
        return self.race.finish_time + self.time_penalty

    def classification(self) -> list[int]:  # as Race.result(), with penalties
        return self.penalties.classification()

    def channels(self) -> tuple:
        return control_channels(self)


class ObedientDrivers(RaceDrivers):
    """Race drivers that do what race control asks. Without an incident they drive exactly as before."""

    def __init__(self, race, control: RaceControl, **options):
        super().__init__(race, **options)
        self.control = control

    def _pit_entry(self, c: int) -> float:
        return min(super()._pit_entry(c), self.control.most_accel[c])

    def _may_defend(self, c: int) -> bool:
        return not self.control.blue[c] and not self.control.no_passing[c]

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        if self.control.no_passing[c]:  # only a car in trouble is worth leaving the line for
            others = others[self.control.passable[others] | (np.abs(ahead[others]) < NEARLY_M)]
        return super()._wanted(c, others, ahead)


def _ways(track) -> tuple[float, float]:
    """Where the safety car leaves the road and joins it; a guess where the approximate pit lane does not fit."""
    try:
        lane = pit_lane(track)
    except ValueError:
        return track.length - 200.0, 300.0  # [E]
    return float(lane.entry_s), float(lane.exit_s)
