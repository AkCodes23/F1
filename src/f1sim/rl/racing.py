"""Training in small races on the car and the circuits of the real races.

Every circuit has its own simulation with the wings, tyres and air of that circuit. The cars on it are split into races
of a few cars each: the learner drives all but one, so it meets slower and faster versions of itself, and the rules
drive the last one, at a pace of its own (rules.py). Some races begin on the grid. Cars are put back more often before the
places where the learner goes off.

Reward: metres of progress, as in env.py, and on top of it
- beating the best and the last time of a section (the live difference that drivers see on the wheel),
- places won in a pass that was held (passing.py), taken from the car that lost them, so that both attacking and defending pay,
- a price for wear: what the lost rubber will cost over the rest of the stint, which is too far away to be learned,
- a small price for being away from the racing line with nobody near,
- with a mix of situations (moments.py), prices for what is paid only after a run has ended: fuel where there is too little, charge,
  broken parts, strikes and penalties (stewards.py), a second move to defend, coming back onto the road in front of somebody, and
  holding up a team-mate that is to be let by,
- prices for running with all four tyres off the road, for contact (more for who ran into the other) and for a crash.
How much of this counts, and how many cars drive alone at first, grows during training: stages.py.

With the extra "aware" (race/awareness.py) more is as in a real race: DRS by the lines of the circuit instead of all the time,
the long tow and the front that loses most in dirty air, a battery and brakes in any state, runs that begin as tales.py draws
them, and prices for contact and a crash that follow what is at stake.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.race_car import CORRECTED
from f1sim.race.awareness import Told
from f1sim.race.contact import resolve_contacts
from f1sim.race.cockpit import Cockpit, action_size, extra_size
from f1sim.race.grid import starting_grid
from f1sim.race.order import DetectionLines
from f1sim.race.sections import Sections
from f1sim.race.sights import look, sight_size
from f1sim.race.trouble import Trouble
from f1sim.race.wake import ERAS, TOW, axles, wake_effect
from f1sim.sim.dynamics import COND
from f1sim.sim.limits import lost
from f1sim.sim.weather import Sky

from . import attacker, damaged, moments, tales
from .blame import SHARED, Blame
from .episodes import CRASH_PENALTY, EPISODE_STEPS, PROGRESS_REWARD, STALL_METRES, STALL_STEPS, STEER_CHANGE_COST
from .extras import Days, Flags
from .mistakes import Mistakes
from .passing import Passes
from .racing_sim import line_offsets, race_sim, wrapped
from .rules import RuleDriver
from .stages import racing_rewards, solo_share
from .stewards import Stewards

RACERS = 5                  # cars in one race, one of them driven by the rules
PASS_REWARD = 0.5           # about as much as 25 m of progress
DELTA_REWARD = 4.0          # times the share of a section's time that was won; 1% is worth 2 m
MOST_DELTA = 0.1            # share of time that counts at most, so that one spin does not drown everything
LINE_COST = 0.002           # for each metre from the racing line and step, with nobody near
LINE_FREE_M, LINE_MOST_M = 0.5, 4.0
ALONE_S = 1.0               # nobody this near, ahead or behind
OFF_COST = 0.1              # per step with all four tyres off: more than full speed brings in
CONTACT_COST = 0.6          # for the car that ran into the other; a third of it for the one that was hit
STILL_TOUCHING = 0.2        # share of that for every further step of the same contact
HARD_HIT = 14.0             # m/s, as in race/race.py: the end of the run
DRS_S = 1.0
NEAR_M = (14.0, 45.0)       # where a car joins a race, ahead of or behind another one
CLEAR_M = 9.0               # m along the road that must be free there
TRIES = 8
RIVAL_PACE = (0.80, 0.97)   # share of the grip that the car of the rules uses, drawn anew for every run
FROM_GRID = 0.15            # share of the races that begin on the grid
GRID_FROM = 10              # ...on one of so many first places, so that turn 1 comes at different speeds
PAST_SHARE = 0.5            # of the rivals that an older version drives instead of the rules, once there is one
MOST_PAST = 4               # versions that are kept: the first one, and the latest others
PRACTICE = 0.5              # share of the other races that begin before a place where cars went off
PRACTICE_M, BIN_M = (80.0, 350.0), 50.0   # how far before it; length of road that counts as one place
FORGET_CRASH = 0.98         # what a crash still counts after the next one
MARBLES, RUBBER = (0.0, 0.4), (0.8, 1.0)   # on the road now and then, or hours of driving would cover it
JOIN_SPEED = (0.95, 1.05)   # times the speed of the car that another one is put next to
WEAR_COST = 24.0            # for a whole stint's wear: half a stint (10 laps) with 2 s a lap less, at 60 m/s
FUEL_KG = (5.0, 70.0)
MOST_WORN = 0.8             # tyres at the start of a run, where 1 is the end of a normal stint
DRY = ("soft", "medium", "hard")
RACE_FOCUS_PASS_REWARD = 1.5
SLIPSTREAM_BONUS = 0.008
SLIPSTREAM_GAP_S = (0.15, 1.0)
BATTLE_BONUS = 0.015
BATTLE_OVERLAP_M = 6.0
PEDAL_CHANGE_COST = 0.004
RACE_FOCUS_FROM_GRID = 0.30
RACE_FOCUS_NEAR_M = (8.0, 28.0)
FUEL_COST = 10.0            # a kg, for a car told that it is FUEL_MARGIN (briefing.py) short: lifting early costs 3 to 7 s a kg at Monza and Spielberg [M]
CHARGE_WORTH = 3.0          # a full battery: 2.4 s at Monaco, less where it is full most of the time [M]
WEAVE_COST = 0.5            # a move to defend that the rules forbid: as much as the place [E]
REJOIN_S, REJOIN_BRAKES, REJOIN_COST = 4.0, 6.0, 0.05    # s after being off in which it pays, a step, for a car behind that has to brake harder than this [E]
MATES_SHARE, HOLDS_SHARE, MATE_HIT = 0.4, 0.5, 2.0       # of the races with two cars of a team; of those where the one behind stays there; times the price of contact [E]
AGGRESSION, CARE = 0.5, 1.5 # how much more a place is worth to the most aggressive driver; times the price of wear for the most careful one [E]
CHARGE, DISC_C = (0.2, 1.0), (300.0, 800.0)   # share of a full battery, and brakes, at the start of a run with "aware"
STINT_LAPS, LAP_MPS = 20.0, 60.0    # for tyres that are worn at the start: how old they are then
STAKE_PRICE = (0.5, 2.0)    # times the price of contact and of a crash, with nothing to lose and with a title at stake
LEAST_DRIFT_MPS = 5.0
CHASE_M, CHASED_M = 50.0, 200.0     # the scale on which a gap counts, and from which on it does not [E]
TOUCH_M = 1.0               # two touching cars of a race are each other's when no further apart than this, on top of their size [E]


class RacingEpisodes:
    """Cars 0..RACERS-1 are the first race, and so on. A car that ends its run joins its race again near another car;
    after `episode_steps` a race starts anew elsewhere."""

    def __init__(self, track: str, n_cars: int, rng, car: str = CORRECTED, episode_steps: int = EPISODE_STEPS,
                 racers: int = RACERS, rivals: int = 1, extras: tuple[str, ...] = (), randomise: bool = False,
                 race_focus: bool = False, mix: str | None = None, full_grid: bool = False, crash_price: float = 1.0, pass_worth: float = 1.0, chase_worth: float = 0.0):
        """`mix`: which situations the races begin with (moments.py); it needs "aware", "flags" and races of RACERS cars.
        `full_grid`: every race begins with all its cars on the grid."""
        if mix and (racers != RACERS or rivals != 1 or not {"aware", "flags"} <= set(extras)):
            raise ValueError(f"a mix of situations needs races of {RACERS} with one rival, and the extras aware and flags")
        if n_cars % racers:
            raise ValueError(f"{n_cars} cars cannot be split into races of {racers}")
        self.sim = sim = race_sim(track, n_cars, car, int(rng.integers(2**31)))
        self.rng, self.episode_steps, self.racers = rng, episode_steps, racers
        self.randomise, self.race_focus, self.full_grid, self.crash_price = randomise, race_focus, full_grid, crash_price
        self.pass_worth, self.chase_worth = pass_worth, chase_worth
        self._grip_scale, self._drag_scale = np.ones(n_cars), np.ones(n_cars)
        self.sky = next(e for e in sim.effects if isinstance(e, Sky))
        self.race, self.present = np.arange(n_cars) // racers, np.ones(n_cars, dtype=bool)
        self._length = np.full(n_cars, sim.tracks[0].length)
        self.sections, self._row = Sections(n_cars, [sim.tracks[0].length], 2), np.zeros(n_cars, dtype=np.int64)
        self._line = line_offsets(track, sim)
        self.steps, self.stalled = np.zeros((2, n_cars), dtype=np.int64)
        self.last_steer, self.last_pedal = np.zeros(n_cars), np.zeros(n_cars)
        self.clock = rng.integers(0, episode_steps // 2, n_cars // racers)  # races do not all end at once
        self._placed, self._touching, self._started = np.zeros((3, n_cars), dtype=bool)
        self._slots, self._wear = np.zeros(n_cars, dtype=np.int64), np.zeros(n_cars)
        self.hits, self.passes = np.zeros((2, n_cars), dtype=np.int64)
        self._passes = Passes(n_cars // racers, racers)
        self._blamed = np.zeros((n_cars // racers, racers, racers))      # share of the blame of (me) for touching (other), while they touch
        self.attacks = True         # whether some rivals do, with "aware"; an exam and drills have the others only
        self.solo_share, self.rewards_share = 0.0, 1.0  # see stages.py; as set here, all of it is racing
        self._from_grid, self._grid = np.zeros(n_cars // racers, dtype=np.int64) - 1, starting_grid(sim.tracks[0], GRID_FROM + racers)
        self.crashes = np.zeros(int(self._length[0] / BIN_M) + 1)
        self.keeps_last, self.last_seen = False, None     # what the learner's cars whose runs ended in this step saw last, in the order of `mine`
        self._by_rules = np.arange(n_cars) % racers >= racers - rivals
        self.mine, self._rivals = np.flatnonzero(~self._by_rules), np.flatnonzero(self._by_rules)
        self._row[self._rivals] = 1  # their times are not the learner's
        self.cockpit = Cockpit(sim, extras)
        self._begin_awareness()
        self._blame = Blame(sim.tracks[0], self._line, sim.car, self.aware and self.aware.corners)
        self.days = Days(self.sky, rng) if "weather" in extras else None
        self.flags = Flags(sim, self.race, rng) if "flags" in extras else None
        self.past = []      # older versions of the learner, which drive some of the rivals; see `remember`
        self._by_past, self._version = np.zeros(n_cars, dtype=bool), np.zeros(n_cars, dtype=np.int64)
        self.rules = RuleDriver(self) if rivals or full_grid else None
        self.mix, self._planned = moments.Mix(mix, self) if mix else None, {}
        self.trouble = Trouble(sim)
        self._store = np.array([p.store_capacity for p in sim.condition.car_params])
        self._fuel, self._charge, self._broken = sim.condition.state.fuel.copy(), np.zeros(n_cars), np.zeros(n_cars)
        self._lets_by, self._asked_for, self._holds = np.full(n_cars, -1), np.zeros(n_cars), np.zeros(n_cars // racers, dtype=bool)
        self._back_since, self._wrong = np.full(n_cars, np.inf), np.zeros(n_cars, dtype=bool)
        self.stewards = Stewards(self) if mix else None
        self.mistakes = Mistakes(self, self._rivals) if mix and rivals else None
        self._lapped_by, self._blue_for, self._wear_price = np.full(n_cars, -1), np.zeros(n_cars), np.ones(n_cars)

    def _begin_awareness(self) -> None:
        self.aware, n, races = self.cockpit.awareness, self.sim.n_cars, len(self.clock)
        self.kind, self._lasts = np.zeros(races, dtype=np.int64), np.full(races, self.episode_steps)   # of the start, tales.py
        self._now, self._day = 0.0, -1                       # s since the start of everything; steps of this day, -1: none yet
        if not self.aware:
            return
        self.aware.meet(self.race, self.present)
        self.ended, self.lost_runs = np.zeros((2, moments.FIRST + len(moments.MOMENTS)), dtype=np.int64)     # runs of the learner's cars, by kind of start
        self.memory, self._who = tales.Memory(self.aware, self.rng), np.zeros(n, dtype=np.int64)
        self._first, self._laps_left = np.full(races, 8), np.full(races, 20.0)
        self._lines = DetectionLines(np.tile(self.aware.detection, (n, 1)), self._length, min_laps=-1)   # the first lap of a run counts from below 0
        self._lines.eligible = self.aware.eligible           # what the driver is shown is what counts

    @property
    def breaks(self) -> bool:
        """Whether contact breaks cars: with a mix, but not in exams and drills, whose marks must stay comparable."""
        return bool(self.mix) and self.attacks and self.trouble.damage is not None

    @property
    def broken(self) -> np.ndarray:
        """What each car has lost in all, 0 for a whole one."""
        d = self.trouble.damage
        if d is None:
            return np.zeros(self.sim.n_cars)
        nose, floor, _, _, wheels = d.felt()
        return nose + floor + (1 - wheels).max(axis=1) + self.trouble.flat + d.failed.any(axis=1)

    def expert(self) -> RuleDriver:
        """The rules, also where no rival needs them."""
        self._expert = self.rules or getattr(self, "_expert", None) or RuleDriver(self)
        return self._expert

    def by_rules(self, cars: np.ndarray) -> np.ndarray:
        """Actions of the rules for these cars. They leave all other switches as they are."""
        actions = np.zeros((len(cars), action_size(self.cockpit.extras)))
        actions[:, :2] = (self.rules.show() if self.rules else self.expert().drive())[cars]
        return actions

    def observe(self, cars=None) -> np.ndarray:
        seen = look(self.sim, self.race, self.present, self.sections, cars, self.aware.reaction.seen() if self.aware else None)
        if not self.cockpit.extras:
            return seen
        free = np.full(self.sim.n_cars, np.inf)
        limits = (free, free, np.isnan(free)) if self.flags is None else (self.flags.limit, self.flags.ahead, self.flags.no_passing)
        further = self.cockpit.look(*limits)
        return np.column_stack([seen, further if cars is None else further[cars]])

    def spawn(self, c: int) -> None:
        sim, rng, first = self.sim, self.rng, self._from_grid[self.race[c]]
        standing = first >= 0 and not self._started[c]
        kind, planned = self.kind[self.race[c]], self._planned.pop(c, None)
        sim.held[c] = False
        usual = {"fuel": float(rng.uniform(*(2.0, 100.0) if self.randomise else FUEL_KG)),
                 "compound": self.days.tyre(DRY) if self.days else str(rng.choice(DRY))}
        sim.fit(c, **usual | self._state_of_car(c, kind, planned))
        if standing:
            slot = first + self._slots[c]
            sim.place(c, self._grid.s[slot], self._grid.lateral[slot])
        elif planned:
            sim.place(c, planned.s, planned.lateral, planned.speed, planned.turned)
            sim.held[c] = planned.held
            self._wear_tyres(c, kind)
        else:
            s, mate = self._free_place(c)
            right, left = sim.tracks[0].widths_at(s)
            speed = sim.safe_speed(c, s) * rng.uniform(0.5, 0.9)
            if mate is not None:
                speed = min(sim.v[mate] * rng.uniform(*JOIN_SPEED), sim.safe_speed(c, s) * 0.9)
            place = speed, rng.uniform(-0.4 * right, 0.4 * left), rng.normal(0, 0.02)
            if kind == tales.TROUBLE:
                speed, beside, turned = tales.out_of_shape(rng, sim.safe_speed(c, s) * 0.95, float(self._line[np.searchsorted(sim.tracks[0].s, s, side="right") - 1]))
                place = speed, float(np.clip(beside, 1.0 - right, left - 1.0)), turned
            sim.place(c, s, place[1], place[0], place[2])
            self._wear_tyres(c, kind)
        if self.randomise:
            self.set_grip(c, rng.uniform(0.90, 1.10))
            self._drag_scale[c] = rng.uniform(0.95, 1.05)
        if c in self._rivals:
            self.rules.pace[c] = rng.uniform(*RIVAL_PACE)
            self._by_past[c] = bool(self.past) and not (planned and planned.attacks) and rng.random() < PAST_SHARE
            if self._by_past[c]:
                self._version[c] = rng.integers(len(self.past))
            if self.mistakes:
                self.mistakes.begin(int(np.searchsorted(self._rivals, c)))
            if self.rules.attacker:
                attacks = self.attacks and not self._by_past[c] and (rng.random() < attacker.SHARE if planned is None else planned.attacks)
                self.rules.attacker.begin(int(np.searchsorted(self._rivals, c)), attacks)
                if attacks:
                    self.rules.pace[c] = rng.uniform(*attacker.PACE)
                elif planned and planned.keeps and not self._by_past[c]:
                    self.rules.attacker.keep(int(np.searchsorted(self._rivals, c)), planned.keeps)
            if planned and planned.slower:
                self.rules.pace[c] = moments.grip_pace(planned.slower)
        if self.aware:
            self._tell(c)
        if self.mix:
            self._give_orders(c, kind, planned)
        self._clean_air(c)
        self.cockpit.usual(np.array([c]))
        self.sections.restart(c)
        self._passes.forget(np.array([c]))
        self.steps[c] = self.stalled[c] = self.last_steer[c] = self.last_pedal[c] = 0
        self._placed[c] = self._started[c] = True
        self._wear[c] = self._worn()[c]
        if self.breaks and not standing and not sim.held[c] and rng.random() < damaged.SHARE:
            damaged.draw(self.trouble, c, rng)
        self._fuel[c], self._charge[c], self._broken[c] = sim.condition.state.fuel[c], sim.condition.state.charge[c] / self._store[c], self.broken[c]
        self._back_since[c] = np.inf

    def set_grip(self, c, share: float) -> None:
        """Of what its tyres and the road would give. The teacher knows it, a driver has to feel it."""
        self._grip_scale[c] = share
        self.sim.cond[c, COND["grip_front"]] = self.sim.cond[c, COND["grip_rear"]] = share

    def _clean_air(self, c) -> None:
        """No downforce lost, until the first step says otherwise: a rule driver would brake for the wake of the run before."""
        self.sim.cond[c, COND["lift_front"]] = self.sim.cond[c, COND["lift_rear"]] = 1.0

    def _wear_tyres(self, c: int, kind: int) -> None:
        rng = self.rng
        worn = rng.uniform(*tales.WORN) if kind == tales.WORN_OUT else rng.uniform(0.0, 0.95 if self.randomise else MOST_WORN)
        if kind == moments.FLYING:
            worn *= 0.1
        if self.aware:
            self._age_tyres(c, worn)
        self.sim.condition.wear_in(c, *np.clip(worn + rng.normal(0, 0.05, 2), 0.0, max(1.0, worn)))

    def _give_orders(self, c: int, kind: int, planned) -> None:
        """With a mix, what a driver is told means something: it changes what is paid, and nobody sees a blue flag for nothing."""
        told = self.aware.told
        self._lapped_by[c], self._blue_for[c], told.blue[c] = planned.lapped_by + self.race[c] * self.racers if planned and planned.lapped_by >= 0 else -1, 0.0, 0.0
        if planned and planned.must_stop is not None:
            told.must_stop[c] = planned.must_stop
        self._lets_by[c], self._asked_for[c], told.let_by[c] = planned.lets_by + self.race[c] * self.racers if planned and planned.lets_by >= 0 else -1, 0.0, 0.0
        self.stewards.begin(c)
        if kind == moments.PUSH:
            told.push[c] = self.rng.choice([-1.0, 1.0])
        elif kind == moments.FLYING:
            told.push[c], told.must_stop[c] = 1.0, 0.0
        self._wear_price[c] = moments.WEAR_PRICE ** -told.push[c] * CARE ** told.style[c, 3]

    def _state_of_car(self, c: int, kind: int, planned=None) -> dict:
        """Tyres, battery and brakes at the start of a run; without "aware" they are always warm and full."""
        if not self.aware:
            return {}
        rng = self.rng
        tyre = {tales.COLD: tales.COLD_C, tales.HOT: tales.HOT_C, moments.GRID: tales.COLD_C}.get(kind)
        if planned and planned.cold:
            tyre = tales.COLD_C
        if kind == moments.FLYING:
            return {"fuel": float(rng.uniform(3.0, 10.0)), "compound": "soft", "brake_temp": float(rng.uniform(*DISC_C)),
                    "charge": float(self.sim.condition.car_params[c].store_capacity)}
        return {"tyre_temp": float(rng.uniform(*tyre)) if tyre else None, "brake_temp": float(rng.uniform(*DISC_C)),
                "charge": float(rng.uniform(*CHARGE) * self.sim.condition.car_params[c].store_capacity)}

    def _age_tyres(self, c: int, worn: float) -> None:
        """Laps and heat that go with this wear. Call `wear_in` afterwards."""
        state, p = self.sim.condition.state, self.sim.condition.car_params[c]
        laps = worn * STINT_LAPS
        state.tyre_laps[c] = round(laps)
        state.aged_front[c] = state.aged_rear[c] = p.ageing_rate[state.compound[c]] * laps * self._length[c] / LAP_MPS

    def _tell(self, c: int) -> None:
        """What car c knows at the start of its run besides what the simulator shows it."""
        rules = c in self._rivals and not self._by_past[c]
        self._who[c] = tales.RULES if rules else tales.PAST if self._by_past[c] else tales.LEARNER
        tales.draw_told(self.aware.told, c, self.rng)
        self.aware.corners.restart(c)
        self.aware.feel.restart(c)
        self.memory.suppose(c, self._who[c], self.rules.pace[c] if rules else 1.0)
        self._lines.reset(np.array([c]))
        if self.present[c]:
            mates = np.flatnonzero((self.race == self.race[c]) & self._placed & self.present & (np.arange(len(self.race)) != c))
            gap = wrapped(self.sim.s[mates] - self.sim.s[c], self._length[c])
            self.aware.eligible[c] = ((gap > 0) & (gap < DRS_S * max(self.sim.v[c], 1.0))).any()
        else:
            self.aware.eligible[c] = self.racers == 1 or self.rng.random() < 0.5    # alone it meets both kinds of straight
        self._follow_race()

    def _follow_race(self) -> None:
        told, shape = self.aware.told, self.present.reshape(-1, self.racers)
        ahead = ((self._gaps() > 0) & shape[:, None, :] & shape[:, :, None]).sum(axis=2).ravel()
        told.position[:] = self._first[self.race] + ahead
        told.laps_left[:] = np.maximum(self._laps_left[self.race] - self.sim.laps, 0.0)

    def begin(self) -> None:
        """All races start anew now."""
        if self.rules:
            self.rules.forget()
        self._placed[:] = False
        self._new_race(np.arange(len(self.clock)))
        for c in range(self.sim.n_cars):
            self.spawn(c)

    def reseed(self, rng) -> None:
        self.rng = rng
        self.sky._rng, self.sky._gust = rng.spawn(1)[0], np.zeros(2)     # the same gusts too, without a draw from `rng`
        for part in (self.days, self.flags, self.memory if self.aware else None):
            if part:
                part._rng = rng

    def forget(self) -> None:
        """Nothing remembered of earlier laps, crashes, passes and contacts, for an exam that is always the same."""
        self._clean_air(slice(None))
        self.sky.resurface()
        self.sky.grip[:], self.sky.depth[:] = 1.0, 0.0       # what the cars felt in their last step
        self.sky.wind[:] = self.sky.headwind[:] = self.sky.crosswind[:] = 0.0
        if self.days:
            self.days.dry()
        if self.flags:
            self.flags.clear()
        self.sections.best[:] = self.sections.last[:] = np.nan
        self.sections.restart(np.arange(self.sim.n_cars))
        self.kind[:], self._day = tales.ORDINARY, -1
        if self.aware:
            self.aware.told = Told(self.sim.n_cars)
            self.aware.corners.restart(np.arange(self.sim.n_cars))
            self.aware.feel.restart(slice(None))
            self.memory.seconds[:] = self.memory.top[:] = np.nan
            self._lines.reset(np.arange(self.sim.n_cars))
            self.aware.eligible[:] = self.racers == 1
        self.crashes[:], self.hits[:], self.passes[:], self._touching[:] = 0.0, 0, 0, False
        self._blamed[:] = 0.0
        self.steps[:], self.stalled[:], self.last_steer[:], self.last_pedal[:], self._wear = 0, 0, 0.0, 0.0, self._worn()

    def _new_race(self, races: np.ndarray) -> None:
        """Where the next start of these races is: on the grid, in a drawn order, or somewhere on the road."""
        from_grid = RACE_FOCUS_FROM_GRID if self.race_focus else FROM_GRID
        for r in races:
            cars = np.flatnonzero(self.race == r)
            self._from_grid[r] = self.rng.integers(GRID_FROM) if self.rng.random() < from_grid else -1
            self._slots[cars], self._started[cars] = self.rng.permutation(self.racers), False
            alone = not self.full_grid and self.solo_share and self.rng.random() < self.solo_share
            self.present[cars] = not alone
            if self.mix:
                self._first[r], self._laps_left[r] = tales.draw_race(self.rng, self.racers)
                self._plan(r, cars)
            elif self.aware:
                self._first[r], self._laps_left[r] = tales.draw_race(self.rng, self.racers)
                self.kind[r] = tales.draw_kind(self.rng) if alone else tales.ORDINARY
                self._lasts[r] = round(self.episode_steps * tales.ALONE[self.kind[r]].seconds / tales.RUN_S)
                if self.kind[r] != tales.ORDINARY:
                    self._from_grid[r] = -1
                if self.full_grid:
                    self.kind[r], self._from_grid[r] = moments.GRID, 0
        self.clock[races] = 0
        if self.aware and self.days:
            if self._day_over():
                self._day = 0
                self.days.new(self.rng.uniform(*RUBBER), self.rng.uniform(*MARBLES))
        elif 0 in races:
            (self.days.new if self.days else self.sky.resurface)(self.rng.uniform(*RUBBER), self.rng.uniform(*MARBLES))

    def _plan(self, r: int, cars: np.ndarray) -> None:
        """What this race begins with, from the mix."""
        rng, kind = self.rng, self.mix.draw(self.rng, self.solo_share)
        self.aware.told.mate[cars], self._holds[r] = -1, rng.random() < HOLDS_SHARE
        if rng.random() < MATES_SHARE:
            self._pair(*rng.choice(cars, 2, replace=False))
        moment = moments.MOMENTS[kind - moments.FIRST] if kind is not None else None
        self.kind[r] = tales.draw_kind(rng) if kind is None else kind
        self.present[cars] = moment is not None and not moment.alone
        seconds = moment.seconds if moment else tales.ALONE[self.kind[r]].seconds
        self._lasts[r] = round(self.episode_steps * seconds / tales.RUN_S)
        self._from_grid[r] = rng.integers(GRID_FROM) if kind == moments.GRID else -1
        self.flags.lift(r)
        starts = self.mix.starts(kind, rng) if moment else None
        self._planned.update(zip(map(int, cars), starts or []))
        for car, start in zip(cars, starts or []):
            if start.lets_by >= 0:
                self._pair(car, cars[start.lets_by])
        if starts and kind == moments.STOPPED:
            wreck, near = starts[-1].s, min(wrapped(starts[-1].s - car.s, self._length[0]) for car in starts[:-1])
            self.flags.warn(r, wreck, 0.0 if near > moments.SEEN_EARLY_M else rng.uniform(*moments.MARSHALS_S), self._lasts[r] * self.sim.dt)
        if starts and kind == moments.SLOW_ZONE:
            self.flags.show(r, max(starts, key=lambda car: wrapped(car.s - starts[0].s, self._length[0])).s + rng.uniform(150, 300))

    def _pair(self, a: int, b: int) -> None:
        """Two cars of one team."""
        self.aware.told.mate[a], self.aware.told.mate[b] = b, a

    def _free_place(self, c: int) -> tuple[float, int | None]:
        """Shortly ahead of or behind another car of the race, and which; or anywhere if it has none yet or is too crowded."""
        mates = np.flatnonzero((self.race == self.race[c]) & self._placed & self.present & (np.arange(len(self.race)) != c))
        length, rng = self._length[c], self.rng
        near_m = RACE_FOCUS_NEAR_M if self.race_focus else NEAR_M
        for _ in range(TRIES if len(mates) else 0):
            mate = rng.choice(mates)
            s = (self.sim.s[mate] + rng.choice([-1, 1]) * rng.uniform(*near_m)) % length
            if (np.abs(wrapped(self.sim.s[mates] - s, length)) > CLEAR_M).all():
                return float(s), mate
        kind = self.kind[self.race[c]]
        if self.crashes.sum() >= 1.0 and (kind in (tales.PRACTICE, tales.TROUBLE) if self.aware and not self.present[c] else rng.random() < PRACTICE):
            there = rng.choice(len(self.crashes), p=self.crashes / self.crashes.sum()) * BIN_M
            return float((there - rng.uniform(*PRACTICE_M)) % length), None
        return float(rng.uniform(0, length)), None

    def _day_over(self) -> bool:
        return self._day < 0 or self._day * self.sim.dt >= tales.DAY_S * self.episode_steps / EPISODE_STEPS

    def charge(self) -> np.ndarray:
        """Share of the battery that is full."""
        condition = self.sim.condition
        return condition.state.charge / self._store

    def _worn(self) -> np.ndarray:
        state = self.sim.condition.state
        return 0.5 * (state.wear_front + state.wear_rear)

    def step(self, actions):
        """(reward, terminated, truncated) per car. `actions` for `mine` only. Call `spawn` for every car that ended before
        the next step."""
        sim, given = self.sim, np.clip(actions, -1, 1)
        actions = np.zeros((sim.n_cars, action_size(self.cockpit.extras)))
        if len(self._rivals):
            if self.mistakes and self.attacks:
                self.mistakes.step()
            actions[self._rivals, :2] = self.rules.for_rivals()
        for k in np.unique(self._version[self._by_past]):
            old = np.flatnonzero(self._by_past & (self._version == k))
            actions[old] = np.clip(self.past[k](self.observe(old)), -1, 1)
        actions[self.mine] = given
        self.cockpit.switch(actions, np.flatnonzero(self._by_past | ~self._by_rules))
        actions = actions[:, :2]
        if self.flags:
            self.flags.update()
        gaps = self._gaps()
        self._surround(gaps)
        before, beside = sim.start + sim.travelled, sim.lateral.copy()
        gained = sim.step(actions)
        severity, blame, wrecked = self._touch(beside)
        touch = severity > 0
        self.steps += 1
        self.clock += 1
        self.stalled = np.where((gained < STALL_METRES) & ~sim.held, self.stalled + 1, 0)
        after = self._gaps()
        if self.aware:
            self._live(before)
        terminated = lost(sim) | (self.stalled >= STALL_STEPS) | (severity > HARD_HIT) | wrecked
        over = self.clock >= self._lasts
        if self.days and (self._day_over() if self.aware else over[0]):  # the weather changes for all of them, so nobody is left on the wrong tyres
            over[:] = True
        truncated = over[self.race] & ~terminated
        price = 1.0 if not self.aware else 1 + self.rewards_share * (STAKE_PRICE[0] * (STAKE_PRICE[1] / STAKE_PRICE[0]) ** self.aware.told.stake - 1)
        if self.mix:
            price = price * self._for_mates(touch)
        reward = (PROGRESS_REWARD * gained - price * self.crash_price * CRASH_PENALTY * terminated - OFF_COST * sim.off
                  - STEER_CHANGE_COST * np.abs(actions[:, 0] - self.last_steer)
                  - price * CONTACT_COST * touch * np.where(self._touching, STILL_TOUCHING, 1.0) * (1 + 2 * blame) / 3
                  + self.rewards_share * (self._for_places(gaps, after) + self._for_time() - self._for_line(after) - WEAR_COST * self._wear_price * self._more_wear()))
        if self.chase_worth:
            reward += self.rewards_share * self._for_chase(gaps, after, terminated)
        if self.race_focus:
            reward = (reward - PEDAL_CHANGE_COST * np.abs(actions[:, 1] - self.last_pedal)
                      + self.rewards_share * self._for_racing(after, touch))
        if self.flags:
            reward -= self.flags.cost()
        if self.mix:
            reward += self.rewards_share * (self._for_later(terminated, blame) - self._for_yielding() - WEAVE_COST * self._wrong - self._for_rejoining(after))
        self.last_steer = actions[:, 0].astype(float)
        self.last_pedal = actions[:, 1].astype(float)
        self.hits += touch & ~self._touching
        self._touching = touch
        self._note_crashes(terminated)
        if self.aware:
            kinds = self.kind[self.race[self.mine]]
            np.add.at(self.ended, kinds, (terminated | truncated)[self.mine])
            np.add.at(self.lost_runs, kinds, terminated[self.mine])
        ended = terminated | truncated
        if self.keeps_last and ended[self.mine].any():      # before the next race changes who is present and what is told
            self.last_seen = self.observe(self.mine[ended[self.mine]])
        self._placed[ended | over[self.race]] = False
        self._new_race(np.flatnonzero(over))
        return reward, terminated, truncated

    def _live(self, before: np.ndarray) -> None:
        """What changes for `aware` in a step: DRS lines, corners, places and laps."""
        sim = self.sim
        self._now, self._day = self._now + sim.dt, self._day + 1
        self._wrong = self.aware.live()
        if len(self.aware.detection):
            self._lines.update(before, sim.start + sim.travelled, np.full(sim.n_cars, self._now), sim.dt, self.race, self.present)
        pace = np.where(self._who == tales.RULES, self.rules.pace if self.rules else 1.0, 1.0)
        self.memory.learn(self.aware.corners.update(self._now, sim.s, sim.v), self._who, pace)
        self._follow_race()

    def _more_wear(self) -> np.ndarray:
        before, self._wear = self._wear, self._worn()
        return np.maximum(self._wear - before, 0.0)

    def _note_crashes(self, terminated: np.ndarray) -> None:
        for c in self.mine[terminated[self.mine]]:
            self.crashes *= FORGET_CRASH
            self.crashes[int(self.sim.s[c] / BIN_M) % len(self.crashes)] += 1.0

    def _gaps(self) -> np.ndarray:
        """m along the road from each car to the others of its race, (races, me, other)."""
        s = self.sim.s.reshape(-1, self.racers)
        return wrapped(s[:, None, :] - s[:, :, None], self._length[0])

    def _surround(self, gaps: np.ndarray) -> None:
        sim = self.sim
        real = {} if not self.aware else {"drift": self.sky.crosswind / np.maximum(sim.v, LEAST_DRIFT_MPS), "tow": TOW}
        drag, down = wake_effect(sim.s, sim.lateral, self.race, self.present, self._length, ERAS["2025"], **real)
        sim.cond[:, COND["drag"]] = drag * self._drag_scale
        sim.cond[:, COND["lift_front"]], sim.cond[:, COND["lift_rear"]] = axles(down, sim.car.aero_front) if self.aware else (down, down)
        if self.racers == 1:  # alone, as in qualifying: free to use
            sim.drs_allowed[:] = True
            return
        if self.aware:
            (start, end), s, length = self.aware.zones.T, sim.s[:, None], self._length[:, None]
            sim.drs_allowed[:] = (((s - start) % length < (end - start) % length) & self.aware.eligible).any(axis=1)
            return
        reach = DRS_S * np.maximum(sim.v, 1.0).reshape(-1, self.racers, 1)
        sim.drs_allowed[:] = ((gaps > 0) & (gaps < reach)).any(axis=2).ravel() | ~self.present

    def _touch(self, beside: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closing speed of each car's contact, its share of the blame (blame.py), and who cannot go on. `beside`: where the cars were a step ago."""
        sim, car, n = self.sim, self.sim.car, self.sim.n_cars
        new = resolve_contacts(sim.x, sim.y, sim.heading, sim.v, sim.vy, sim.yaw_rate, sim.mass, np.full(n, car.yaw_inertia),
                               np.full(n, car.length), np.full(n, car.width), self.race, self.present, sim.s, self._length, sim.dt)
        self._blamed = self._to_blame(new.severity > 0, beside)
        self._passes.barge(self._blamed >= SHARED)
        for c in np.flatnonzero(new.severity > 0):
            sim.x[c], sim.y[c], sim.v[c], sim.vy[c], sim.yaw_rate[c] = (a[c] for a in new[:5])
            sim.relocate(c)
        wrecked = np.zeros(n, dtype=bool)
        if self.breaks:
            damage, hit = self.trouble.damage, np.flatnonzero(new.severity > 0)
            if len(hit):
                damage.struck(sim, hit, new.touch[hit])
            wrecked = damage.stopped | (new.touch[:, 0] > damage.crash.wreck)
        return new.severity, self._blamed.max(axis=2).ravel(), wrecked

    def _to_blame(self, touch: np.ndarray, beside: np.ndarray) -> np.ndarray:
        """(races, me, other): my share of the blame for touching the other. Of several cars that touch in one race, those beside each
        other. What is decided when they meet holds until they part: then the push of the contact moves them, not the drivers."""
        shape, sim, car = (-1, self.racers), self.sim, self.sim.car
        share = np.zeros((len(self.clock), self.racers, self.racers))
        if not touch.any():
            return share
        gaps, lateral, touch = self._gaps(), sim.lateral.reshape(shape), touch.reshape(shape)
        near = (np.abs(gaps) < car.length + TOUCH_M) & (np.abs(lateral[:, None, :] - lateral[:, :, None]) < car.width + TOUCH_M)
        r, a, b = np.nonzero(np.triu(near & touch[:, :, None] & touch[:, None, :], 1))
        pair = np.column_stack([a, b]) + r[:, None] * self.racers
        mine = self._blame.of(gaps[r, a, b], sim.s[pair], sim.lateral[pair], beside[pair], sim.v[pair], sim.dt)
        mine = np.where(sim.held[pair[:, 1]], 1.0, np.where(sim.held[pair[:, 0]], 0.0, mine))     # a car that stands there
        known = self._blamed[r, a, b] + self._blamed[r, b, a] > 0
        share[r, a, b] = np.where(known, self._blamed[r, a, b], mine)
        share[r, b, a] = 1 - share[r, a, b]
        return share

    def _for_places(self, before: np.ndarray, after: np.ndarray | None = None) -> np.ndarray:
        """A pass counts once it was held (passing.py). Where passing is forbidden it costs at once, and none is won."""
        shape = (-1, self.racers)
        seen = before, self._gaps() if after is None else after, self.sim.off.reshape(shape), self.present.reshape(shape)
        due = self._passes.settle(*seen)
        settled = (due.sum(axis=2) - due.sum(axis=1)).ravel()
        self.passes += np.maximum(settled, 0)
        if self.mix:
            won, given = self._worth()
            settled = ((due * won).sum(axis=2) - (due * given).sum(axis=1)).ravel() * (1 + AGGRESSION * self.aware.told.aggression)
        if self.flags and (slow := self.flags.no_passing).any():
            made = Passes.made(*seen) & ~self.sim.held.reshape(shape)[:, None, :]       # going round a car that stands there is allowed
            settled = np.where(slow, -made.sum(axis=2).ravel(), settled)
        pass_reward = RACE_FOCUS_PASS_REWARD if self.race_focus else PASS_REWARD
        return self.pass_worth * pass_reward * settled

    def _for_chase(self, before: np.ndarray, after: np.ndarray, terminated: np.ndarray) -> np.ndarray:
        """Getting nearer to the car ahead and away from the one behind, a little with every metre. A place counts only 3 s after the pass, where
        about half of it is left for the driver that decides to try, and a try that fails brings in nothing: a driver that only saw that price
        fell back from slower cars. What one car wins here the other loses, and it adds up to the same by every way between two gaps, so there
        is nothing to win by going back and forth. Off the road and after a push nothing is won, and a car that goes out gives back what it is ahead."""
        shape = (-1, self.racers)
        present, off = self.present.reshape(shape), self.sim.off.reshape(shape)
        near = (np.abs(before) < CHASED_M) & (np.abs(after) < CHASED_M) & present[:, :, None] & present[:, None, :]
        near[:, np.arange(self.racers), np.arange(self.racers)] = False
        ahead = 0.5 * (1 - np.tanh(after / CHASE_M))                # 0 well behind the other car, 1 well ahead of it
        won = np.where(near, ahead - 0.5 * (1 - np.tanh(before / CHASE_M)), 0.0)
        pushed = self._blamed >= SHARED
        won = np.where((off[:, :, None] | pushed) & (won > 0), 0.0, won)
        won = np.where((off[:, None, :] | np.swapaxes(pushed, 1, 2)) & (won < 0), 0.0, won)     # and the other one loses nothing by it
        won = np.where(terminated.reshape(shape)[:, :, None], np.where(near, -ahead, 0.0), np.where(terminated.reshape(shape)[:, None, :], 0.0, won))
        if self.flags:
            won = np.where(self.flags.no_passing.reshape(shape)[:, :, None], 0.0, won)
        if self.mix:
            worth, given = self._worth()
            won = won * np.where(won > 0, worth, np.swapaxes(given, 1, 2))
        return self.chase_worth * PASS_REWARD * won.sum(axis=2).ravel()

    def _worth(self) -> tuple[np.ndarray, np.ndarray] | tuple[float, float]:
        """What a place is worth to the car that wins it and costs the one that loses it, (races, winner, loser)."""
        if not self.mix:
            return 1.0, 1.0
        shape = -1, self.racers
        won = np.ones((len(self.clock), self.racers, self.racers))
        if self.mix.craft:                          # a place that changes by itself when one of the two has stopped
            stops = self.aware.told.must_stop.reshape(shape) > 0
            won[stops[:, :, None] != stops[:, None, :]] = moments.FREE_PLACE
        won[self.stewards.places_that_change()] = moments.FREE_PLACE
        won[np.broadcast_to(self.sim.held.reshape(shape)[:, None, :], won.shape)] = 0.0
        lost_ = won.copy()
        for by in (self._lapped_by, self._lets_by):
            for c in np.flatnonzero(by >= 0):       # letting it by costs nothing, and going past it again brings nothing
                r, me, other = self.race[c], c % self.racers, by[c] % self.racers
                lost_[r, other, me] = won[r, me, other] = 0.0
        for c in np.flatnonzero(self.aware.told.let_by < 0):        # a team-mate that is not to be passed
            r, me, other = self.race[c], c % self.racers, self.aware.told.mate[c] % self.racers
            won[r, me, other] = lost_[r, me, other] = 0.0
        return won, lost_

    def _for_yielding(self) -> np.ndarray:
        """Shows the blue flag to a car that is being lapped and the order to one whose team-mate is quicker, and charges both for
        holding the other one up. Tells who is behind a team-mate that he may not pass."""
        told = self.aware.told
        told.blue[:], cost = self._held_up(self._lapped_by, self._blue_for, moments.BLUE_S, moments.BLUE_FREE_S)
        told.let_by[:], more = self._held_up(self._lets_by, self._asked_for, moments.ORDER_S, moments.ORDER_FREE_S)
        if (told.mate >= 0).any():
            ahead = np.where(self._gaps() > 0, self._gaps(), np.inf)
            ahead[~np.broadcast_to(self.present.reshape(-1, 1, self.racers), ahead.shape)] = np.inf
            first = ahead.argmin(axis=2).ravel() + self.race * self.racers
            near = ahead.min(axis=2).ravel() < moments.ORDER_S * np.maximum(self.sim.v, 10.0)
            stays = self._holds[self.race] & near & (first == told.mate) & (self._lets_by[told.mate] < 0) & (told.let_by == 0)
            told.let_by[stays] = -1.0
        return cost + more

    def _held_up(self, by: np.ndarray, seconds: np.ndarray, near_s: float, free_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(told, cost) of every car that has to let the car `by` go. `seconds`: for how long it has been asked."""
        sim = self.sim
        asked, cost = np.zeros((2, sim.n_cars))
        for c in np.flatnonzero(by >= 0):
            behind = wrapped(sim.s[c] - sim.s[by[c]], self._length[c])
            if behind < -sim.car.length or self.steps[by[c]] < self.steps[c]:     # it is past, or went out and came back
                by[c] = -1
            elif behind < near_s * max(sim.v[by[c]], 10.0):
                asked[c], seconds[c] = 1.0, seconds[c] + sim.dt
                cost[c] = moments.HELD_UP_COST * (seconds[c] > free_s)
        return asked, cost

    def _for_mates(self, touch: np.ndarray) -> np.ndarray:
        """Times the price of contact: nothing is worse for a team than its two cars touching."""
        mate = self.aware.told.mate
        return np.where(touch & (mate >= 0) & touch[mate], MATE_HIT, 1.0)

    def _for_later(self, terminated: np.ndarray, blame: np.ndarray) -> np.ndarray:
        """What is paid only long after a run: fuel, charge, broken parts, strikes and penalties."""
        state, told = self.sim.condition.state, self.aware.told
        fuel, charge, broken = state.fuel.copy(), self.charge(), self.broken
        burnt, charged, harm = self._fuel - fuel, charge - self._charge, np.maximum(broken - self._broken, 0.0)
        self._fuel, self._charge, self._broken = fuel, charge, broken
        strikes = self.stewards.judge(self._blamed, (harm > damaged.HARMED) | terminated)
        return (CHARGE_WORTH * charged - FUEL_COST * np.maximum(-told.fuel, 0.0) * burnt
                - damaged.COST * harm * ~terminated * (1 + 2 * blame) / 3 - strikes)

    def _for_rejoining(self, gaps: np.ndarray) -> np.ndarray:
        """A car that comes back onto the road pays for one behind it that has to brake hard."""
        sim, shape = self.sim, (-1, self.racers)
        self._back_since = np.where(sim.off, 0.0, self._back_since + sim.dt)
        back = self._back_since < REJOIN_S
        if not back.any():
            return np.zeros(sim.n_cars)
        lateral, v = sim.lateral.reshape(shape), sim.v.reshape(shape)
        behind = (gaps < 0) & self.present.reshape(shape)[:, None, :]
        in_way = np.abs(lateral[:, None, :] - lateral[:, :, None]) < sim.car.width + TOUCH_M
        closing = np.maximum(v[:, None, :] - v[:, :, None], 0.0)
        brakes = closing**2 / (2 * np.maximum(-gaps - sim.car.length, 1.0))
        return REJOIN_COST * (back & (behind & in_way & (brakes > REJOIN_BRAKES)).any(axis=2).ravel())

    def _for_racing(self, gaps: np.ndarray, touch: np.ndarray) -> np.ndarray:
        """Clean slipstream/drafting and wheel-to-wheel battle bonuses on track without contact."""
        if self.racers == 1:
            return np.zeros(self.sim.n_cars)
        sim = self.sim
        valid = ~np.eye(self.racers, dtype=bool) & self.present.reshape(-1, self.racers)[:, None, :]
        gap_s = gaps / np.maximum(sim.v, 1.0).reshape(-1, self.racers, 1)
        low, high = SLIPSTREAM_GAP_S
        drafting = (valid & (gap_s >= low) & (gap_s <= high)).any(axis=2).ravel()
        battling = (valid & (np.abs(gaps) < BATTLE_OVERLAP_M)).any(axis=2).ravel()
        clean = self.present & ~sim.off & ~touch
        return clean * (SLIPSTREAM_BONUS * drafting + BATTLE_BONUS * battling)

    def _for_time(self) -> np.ndarray:
        sim = self.sim
        done = self.sections.update(sim.t, sim.s, sim.v, sim.track_id, self._row)
        better = -0.5 * (np.clip(self.sections.to_best, -MOST_DELTA, MOST_DELTA) + np.clip(self.sections.to_last, -MOST_DELTA, MOST_DELTA))
        return DELTA_REWARD * np.where(done, better, 0.0)

    def _for_line(self, gaps: np.ndarray | None = None) -> np.ndarray:
        sim = self.sim
        reach = ALONE_S * np.maximum(sim.v, 10.0).reshape(-1, self.racers, 1)
        others = ~np.eye(self.racers, dtype=bool)
        alone = ~((np.abs(self._gaps() if gaps is None else gaps) < reach) & others).any(axis=2).ravel() | ~self.present
        away = np.abs(sim.lateral - self._line[sim.near])
        return LINE_COST * alone * np.clip(away - LINE_FREE_M, 0.0, LINE_MOST_M)


class RacingFields:
    """Races on several circuits for the learners: the same number of cars on each, all seen as one row of cars."""

    def __init__(self, tracks, n_envs: int, car: str = CORRECTED, seed=0, episode_steps: int = EPISODE_STEPS,
                 racers: int = RACERS, extras: tuple[str, ...] = (), randomise: bool = False,
                 race_focus: bool = False, mix: str | None = None, full_grids: tuple[str, ...] = (), company: float = 0.0,
                 crash_price: float = 1.0, pass_worth: float = 1.0, chase_worth: float = 0.0):
        """`seed`: a number, or a list with the seed of each circuit. `full_grids`: circuits on which every race is a start with
        all FIELD cars, each of them a learner. `company`: at least this share of the time in company, also while everybody still
        learns to drive alone; racing pays nothing then, but what a driver sees of others is no longer new to it later.
        `crash_price`: how many times the usual price leaving the road costs; `pass_worth`: the same for a place won or lost.
        `chase_worth`: what getting from well behind a car to well ahead of it brings in on the way (racing.py, _for_chase), in places.
        Exams look at neither."""
        learners = racers - 1
        if full_grids and ("aware" not in extras or n_envs // len(tracks) % tales.FIELD):
            raise ValueError(f"full grids need the extra aware and a multiple of {tales.FIELD} cars on each circuit")
        if n_envs % (len(tracks) * learners):
            raise ValueError(f"{n_envs} cars do not fill races with {learners} learners on {len(tracks)} circuits")
        each, seeds = n_envs // len(tracks), seed if isinstance(seed, list) else np.random.SeedSequence(seed).spawn(len(tracks))
        full, usual = dict(racers=tales.FIELD, rivals=0, full_grid=True), dict(racers=racers, mix=mix)
        self.fields = [RacingEpisodes(track, each if track in full_grids else each // learners * racers, np.random.default_rng(s), car, episode_steps,
                                      extras=extras, randomise=randomise, race_focus=race_focus, crash_price=crash_price, pass_worth=pass_worth, chase_worth=chase_worth,
                                      **(full if track in full_grids else usual))
                       for track, s in zip(tracks, seeds)]
        for field in self.fields:
            field.keeps_last = True
        self._company = company
        self._each, self._returns, self.num_envs = each, np.zeros(n_envs), n_envs
        self._actions_each = action_size(extras)
        self.sizes = sight_size(car) + extra_size(extras), self._actions_each     # of what a car sees and does

    def remember(self, policy) -> None:
        """`policy`: a frozen version of the learner, for some of the rivals."""
        for field in self.fields:
            field.past = [*field.past[:1], *field.past[1:][-(MOST_PAST - 2):], policy]

    def grow(self, progress: float, crash_price: float | None = None) -> None:
        """`progress`: share of the training time that is used up. Races that begin from now on follow it; `crash_price` counts at once."""
        for field in self.fields:
            if crash_price is not None:
                field.crash_price = crash_price
            field.solo_share, field.rewards_share = min(solo_share(progress), 1 - self._company), racing_rewards(progress)

    def lessons(self, on: bool) -> None:
        """While they are on, every new day is dry. Call `reset` after they begin."""
        for field in self.fields:
            if field.days:
                field.days.always_dry, field._day = on, -1 if on else field._day

    def reset(self):
        for field in self.fields:
            clock = field.clock.copy()
            field.begin()
            field.clock[:] = clock
        self._returns[:] = 0
        return np.concatenate([field.observe(field.mine) for field in self.fields])

    def step(self, actions):
        self._actions = actions
        return self.step_wait()

    def step_wait(self):
        parts = [self._step_field(k, field) for k, field in enumerate(self.fields)]
        obs, reward, done = (np.concatenate(column) for column in list(zip(*parts))[:3])
        return obs, reward.astype(np.float32), done, [info for part in parts for info in part[3]]

    def starts(self) -> dict[str, dict[str, int]]:
        """Runs that ended since the last call, and crashes among them, by kind of start; empty without "aware"."""
        fields = [field for field in self.fields if field.aware]
        found = {name: {"ended": int(sum(f.ended[k] for f in fields)), "lost": int(sum(f.lost_runs[k] for f in fields))}
                 for k, name in enumerate(tales.NAMES + moments.NAMES) if k < moments.FIRST or any(f.mix or f.full_grid for f in fields)} if fields else {}
        for field in fields:
            field.ended[:] = field.lost_runs[:] = 0
        return found

    def teacher(self):
        """For the Apprentice: the rules on the racing line, which also keep their distance."""
        switches = np.zeros((self.num_envs, self._actions_each - 2))  # left as they are
        return lambda: np.column_stack([np.concatenate([field.rules.show()[field.mine] for field in self.fields]), switches])

    def _step_field(self, k: int, field: RacingEpisodes):
        mine, returns = field.mine, self._returns[k * self._each:(k + 1) * self._each]  # the second one is a view
        rewards, terminated, truncated = field.step(self._actions[k * self._each:(k + 1) * self._each])
        returns += rewards[mine]
        obs, infos, ended = field.observe(mine), [{} for _ in mine], terminated | truncated
        for i, last in zip(np.flatnonzero(ended[mine]), field.last_seen if ended[mine].any() else ()):
            c = mine[i]
            infos[i] = {"terminal_observation": last.copy(), "TimeLimit.truncated": bool(truncated[c]),
                        "episode": {"r": float(returns[i]), "l": int(field.steps[c]), "t": 0.0}, "off_track": bool(field.sim.off[c])}
            returns[i] = 0
        for c in np.flatnonzero(ended):
            field.spawn(c)
        if (anew := np.flatnonzero(ended[mine])).size:  # the others see who joined one step later
            obs[anew] = field.observe(mine[anew])
        return obs, rewards[mine], ended[mine], infos
