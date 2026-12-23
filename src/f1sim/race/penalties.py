"""Penalties: what they cost and how they are served (`Penalties`), and the watch that hands them out (`Stewards`).

[R] published, [E] estimate.
  [1] FIA 2026 F1 Regulations, Section B (Sporting), issue 07, 25 June 2026
      B1.9.6b  5 and 10 s: served standing at the next stop before work starts, else added to the finishing time
      B1.9.6c  drive-through: not under a VSC or safety car; 20 s instead when imposed in the last three laps
      B1.8.4   yellow flags: slow down; double yellow: significantly
      B1.8.6   off the track: no part of the car touches it; the white lines belong to it, the kerbs do not
      B5.12.2b, B5.13.2b  stay above the minimum time at least once in every marshalling sector
  [2] FIA 2026 F1 Penalty Guidelines, version 01 (the usual penalties; stewards may differ)
      passing under VSC or safety car: 1 car 10 s, 2 cars drive-through, place given back: nothing
      minimum time missed: 2 or 3 sectors 5 s, 4: 10 s, 5: drive-through; below it when the VSC ends: 5 s, >3 s: 10 s,
      >5 s: drive-through; single yellow: 10 s or drive-through; collision: 10 s, without consequence nothing
      track limits: third offence black and white flag, 4th and each more 5 s
      (which row of the table this belongs to is not clear in the text we read: taken as track limits [E])
Simplified [E]: stop-and-go penalties (double yellow, 3 or more cars passed, 6 sectors) are given as drive-throughs. A
drive-through nobody can serve (no pit lane in this race, or the flag came first) costs its 20 s. Who is to blame for
a collision is only judged by who was behind. Left out: grid drops, reprimands, penalty points, black flags.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.sim.telemetry import Channel

from .grid import CAR_LENGTH_M

FIVE, TEN, DRIVE_THROUGH = "5 s", "10 s", "drive-through"
SECONDS = {FIVE: 5.0, TEN: 10.0, DRIVE_THROUGH: 20.0}  # [R][1]
LAST_LAPS = 3              # [R][1]: a drive-through imposed this late is not driven
CALL_BEFORE_M = 600.0      # a drive-through needs this much road before the pit entry [E]
FREE_STRIKES = 3           # [R][2]
STRIKE_PAUSE_S = 3.0       # leaving the track again this soon is the same offence [E]
PUSHED_S = 2.0             # off the track this soon after a contact is excused [E]
JUDGE_AFTER_S = 5.0        # the consequence of a collision is known by then [E]
GIVE_BACK_S = 10.0         # time to give a place back [E]
NOTICE_S = 3.0             # a pass this soon after passing was forbidden is excused [E]
NEARBY_M = 60.0            # passing is only followed between cars this close
SLOWED_SHARE = 0.5         # a car slower than this share of the passing car's speed has an obvious problem [E]
TIMING_SLACK = 0.98        # share of the allowed sector time that still counts as slowing for a yellow flag [E]
MOVING_MPS = 10.0          # a slower car off the track has other worries [E]


class Entry(NamedTuple):
    time: float
    car: int
    reason: str
    penalty: str  # FIVE, TEN, DRIVE_THROUGH or "" for a warning


class Penalties:
    """`seconds` and `drive_throughs`: not served yet. `time_penalty`: what they add to the finishing time."""

    def __init__(self, race):
        n = race.sim.n_cars
        self.race, self.log = race, []
        self.seconds, self.drive_throughs = np.zeros(n), np.zeros(n, dtype=np.int64)
        self._late = np.zeros(n, dtype=np.int64)            # drive-throughs that are not driven
        self._due, self._paid = np.zeros(n), np.zeros(n)    # at this stop
        self._called, self._inside = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)

    @property
    def time_penalty(self) -> np.ndarray:
        return self.seconds + SECONDS[DRIVE_THROUGH] * self.drive_throughs

    def classification(self) -> list[int]:
        race, time = self.race, self.race.finish_time + self.time_penalty
        done = ~np.isnan(time)
        return sorted(range(len(time)), key=lambda c: (False, -race.flag_laps[c], time[c]) if done[c]
                      else (True, -race.distance[c], 0))

    def warn(self, c: int, reason: str) -> None:
        self.log.append(Entry(self.race.t, int(c), reason, ""))

    def give(self, c: int, kind: str, reason: str) -> None:
        if kind not in SECONDS:
            raise ValueError(f"no penalty {kind!r}; there are {', '.join(SECONDS)}")
        self.log.append(Entry(self.race.t, int(c), reason, kind))
        if kind == DRIVE_THROUGH:
            self.drive_throughs[c] += 1
            self._late[c] += self.race.laps - self.race.laps_done[c] <= LAST_LAPS
        else:
            self.seconds[c] += SECONDS[kind]

    def serve(self, neutral: bool) -> None:
        """Once per step: call cars in for drive-throughs and hold cars that stand in their box with a penalty."""
        pits = self.race.pits
        if pits is None:
            return
        entered = pits.inside & ~self._inside
        self._inside = pits.inside.copy()
        if not self.time_penalty.any():
            return
        through = entered & self._called
        pits._served[through] = True  # nothing to do at the box, so it does not stop
        self.drive_throughs[through] -= 1
        self._called &= ~entered
        self._due = np.where(entered & ~through, self.seconds, self._due)
        self._hold(pits)
        self._call(pits, neutral)

    def _hold(self, pits) -> None:
        """The clock of the stop starts only when the penalty is over."""
        dt = self.race.sim.dt
        held = pits.inside & ~pits._served & (pits._stand > 0) & (self._due > 0)
        pits._stand[held] = dt
        self._paid[held] += dt
        done = held & (self._paid >= self._due - dt / 2)
        self.seconds[done] -= self._due[done]
        self._due[done] = self._paid[done] = 0.0

    def _call(self, pits, neutral: bool) -> None:
        race, sim = self.race, self.race.sim
        to_entry = (pits.lane.entry_s - sim.s) % sim.tracks[0].length
        if neutral:
            cancelled = self._called & (to_entry > CALL_BEFORE_M)
            pits.calls[cancelled] = -1
            self._called &= ~cancelled
            return
        ready = ((self.drive_throughs > self._late) & ~self._called & ~pits.inside & (pits.calls < 0) & race.running
                 & np.isnan(race.finish_time) & (to_entry > CALL_BEFORE_M))
        pits.calls[ready] = sim.condition.state.compound[ready]  # only to open the lane: no tyres are changed
        self._called |= ready


class Stewards:
    """Watches every step and gives penalties. `control` says what is flagged and who may pass whom."""

    def __init__(self, control, book: Penalties):
        race = control.race
        n = race.sim.n_cars
        self.control, self.race, self.book = control, race, book
        self.strikes = np.zeros(n, dtype=np.int64)
        self._struck, self._pushed = np.full(n, -np.inf), np.full(n, -np.inf)
        self._off, self._hits = race.sim.off.copy(), race.hits.copy()
        self._behind = np.zeros((n, n), dtype=bool)
        self._passed_at = np.full((n, n), np.nan)          # [who passed, whom]: not given back yet
        self._forbidden = np.zeros(n)                      # seconds since passing was forbidden
        self._victim, self._place, self._hit_at = np.full(n, -1), np.zeros(n, dtype=np.int64), np.zeros(n)
        self._sector, self._entered = control.sector.copy(), np.full(n, np.nan)
        self._flag = np.zeros(n, dtype=np.int64)           # shown at the entry of the sector
        self._ideal_time = np.zeros(n)                     # s at the ideal speed for the road driven in this sector
        self._timed = np.zeros(n, dtype=bool)
        self.delta, self._kept, self._red = np.zeros(n), np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64)
        self._position = race.order.position.copy()

    def update(self, gained: np.ndarray) -> None:
        """`gained`: metres driven by each car in this step."""
        self._minimum_time(gained)
        self._sectors()
        self._passing()
        self._collisions()
        self._track_limits()
        self._position = self.race.order.position.copy()

    # --- speed ---------------------------------------------------------------------------------------------------

    def _minimum_time(self, gained) -> None:
        control, held = self.control, self.race.sim.held
        timed = control.timed
        new, over = timed & ~self._timed, self._timed & ~timed
        for c in np.flatnonzero(over & self.race.running):
            self._judge_time(c)
        self._timed = timed.copy()
        self.delta[new], self._red[new], self._kept[new] = 0.0, 0, True  # the sector it starts in does not count [E]
        needed = gained / (control.neutral_share * control.ideal[self.race.sim.near])
        self.delta += np.where(timed & ~held, self.race.sim.dt - needed, 0.0)
        self._kept |= self.delta > 0

    def _judge_time(self, c: int) -> None:
        red, short = self._red[c], -self.delta[c] if self.control.vsc_over else 0.0
        if red >= 5 or short > 5:
            kind = DRIVE_THROUGH
        elif red == 4 or short > 3:
            kind = TEN
        elif red >= 2 or short > 0:
            kind = FIVE
        else:
            return
        self.book.give(c, kind, "too fast under the virtual safety car" if self.control.vsc_over
                       else "too fast under the safety car")

    def _sectors(self) -> None:
        """At the end of each marshalling sector: was the car slow enough?"""
        control, t, sim = self.control, self.race.t, self.race.sim
        sector = control.sector
        self._ideal_time += np.abs(sim.v) * sim.dt / control.ideal[sim.near]  # the inside of a bend is shorter
        left = np.flatnonzero(sector != self._sector)
        if not len(left):
            return
        counts = self._timed[left] & ~self.race.sim.held[left]
        self._red[left] += counts & ~self._kept[left]
        self._kept[left] = ~counts
        allowed = self._ideal_time[left] / control.yellow_share[self._flag[left]]
        fast = (self._flag[left] > 0) & ~self._timed[left] & (t - self._entered[left] < TIMING_SLACK * allowed)
        for c in left[fast & self.race.running[left] & ~self.race.sim.held[left]]:
            double = int(self._flag[c] == 2)
            self.book.give(c, DRIVE_THROUGH if double else TEN, f"too fast under {'double ' * double}yellow flags")
        self._sector[left], self._entered[left], self._ideal_time[left] = sector[left], t, 0.0
        self._flag[left] = np.where(control.flag_age[sector[left]] > NOTICE_S, control.flags[sector[left]], 0)

    # --- other cars ----------------------------------------------------------------------------------------------

    def _passing(self) -> None:
        control, t = self.control, self.race.t
        self._forbidden = np.where(control.no_passing, self._forbidden + self.race.sim.dt, 0.0)
        waiting = ~np.isnan(self._passed_at)
        if not control.no_passing.any() and not waiting.any():
            self._behind[:] = False
            return
        ahead, there = control.ahead, control.present & self.race.running
        near = (np.abs(ahead) < NEARBY_M) & there & there[:, None]
        passed = self._behind & near & (ahead < -CAR_LENGTH_M)  # was behind and is now clear ahead
        self._behind = near & ((ahead > CAR_LENGTH_M) | self._behind & ~passed)
        wrong = passed & (self._forbidden > NOTICE_S)[:, None] & ~control.passable
        wrong &= ~(control.exempt[:, None] & ~control.exempt)
        v = np.abs(self.race.sim.v)
        wrong &= v >= SLOWED_SHARE * v[:, None]  # [R][1] B5.13.2c viii: a car that slows with an obvious problem
        self._passed_at[wrong & ~passed.T & ~waiting.T] = t  # taking a lost place back is right
        self._passed_at[passed.T | ~there] = np.nan  # given back, or the other car is gone
        with np.errstate(invalid="ignore"):
            late = (t - self._passed_at > GIVE_BACK_S).any(axis=1)
        for c in np.flatnonzero(late):
            cars = int((~np.isnan(self._passed_at[c])).sum())
            self.book.give(c, TEN if cars == 1 else DRIVE_THROUGH, f"passing {cars} car{'s' * (cars > 1)} under "
                           "yellow flags or a safety car")
            self._passed_at[c] = np.nan

    def _collisions(self) -> None:
        race, t = self.race, self.race.t
        hit = np.flatnonzero(race.hits > self._hits)
        self._hits = race.hits.copy()
        self._pushed[hit] = t
        if len(hit) > 1:
            self._note(hit)
        due = np.flatnonzero((self._victim >= 0) & (t - self._hit_at > JUDGE_AFTER_S))
        for c in due:
            other = self._victim[c]
            if race.out[other] or race.order.position[other] > self._place[c]:
                self.book.give(c, TEN, f"causing a collision with car {other}")
        self._victim[due] = -1

    def _note(self, hit: np.ndarray) -> None:
        """Remember who ran into the back of whom. Side by side nobody is to blame; nor on the first lap [E]."""
        gap = self.control.ahead[np.ix_(hit, hit)]
        gap = np.where((gap > CAR_LENGTH_M / 2) & (gap < 1.5 * CAR_LENGTH_M), gap, np.inf)
        front = gap.argmin(axis=1)
        blame = np.isfinite(gap.min(axis=1)) & (self._victim[hit] < 0) & (self.race.laps_done[hit] > 0)
        blame &= ~self.control.passable[hit[front]] & np.isnan(self.race.finish_time[hit])
        cars, others = hit[blame], hit[front[blame]]
        self._victim[cars], self._hit_at[cars], self._place[cars] = others, self.race.t, self._position[others]

    # --- the road ------------------------------------------------------------------------------------------------

    def _track_limits(self) -> None:
        race, sim, t = self.race, self.race.sim, self.race.t
        left = sim.off & ~self._off & race.running & ~sim.held & np.isnan(race.finish_time) & (sim.v > MOVING_MPS)
        self._off = sim.off.copy()
        left &= (t - self._struck > STRIKE_PAUSE_S) & (t - self._pushed > PUSHED_S)
        self._struck[left] = t
        self.strikes += left
        for c in np.flatnonzero(left):
            if self.strikes[c] > FREE_STRIKES:
                self.book.give(c, FIVE, f"track limits, {self.strikes[c]} times")
            else:
                last = self.strikes[c] == FREE_STRIKES
                self.book.warn(c, "track limits, " + ("black and white flag" if last else f"warning {self.strikes[c]}"))


def control_channels(control) -> tuple[Channel, ...]:
    everyone = lambda value: np.full(control.race.sim.n_cars, float(value))
    return (Channel("flag", "race", "", "at this car's place: 0 green, 1 yellow, 2 double yellow",
                    lambda p: control.flags[control.sector]),
            Channel("blue_flag", "race", "", "1 when about to be lapped", lambda p: control.blue),
            Channel("race_control", "race", "", "0 green, 1 VSC, 2 VSC ending, 3 safety car, 4 in this lap, 5 restart, 6 red flag, 7 formation lap",
                    lambda p: everyone(control.state)),
            Channel("penalty", "race", "s", "added to the finishing time unless served", lambda p: control.time_penalty),
            Channel("track_limits", "race", "", "times off the track", lambda p: control.warnings))
