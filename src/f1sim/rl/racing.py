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
- prices for running with all four tyres off the road, for contact (more for who ran into the other) and for a crash.
How much of this counts, and how many cars drive alone at first, grows during training: stages.py.
"""
from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.race.contact import resolve_contacts
from f1sim.race.cockpit import Cockpit, action_size, extra_size
from f1sim.race.grid import starting_grid
from f1sim.race.sections import Sections
from f1sim.race.sights import look, sight_size
from f1sim.race.wake import ERAS, wake_effect
from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import Damage
from f1sim.sim.dynamics import COND
from f1sim.sim.expert import plan_for
from f1sim.sim.practice import World
from f1sim.sim.full import all_effects
from f1sim.sim.limits import lost
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.weather import Sky, Weather
from f1sim.track.facts import FACTS

from .env import (CRASH_PENALTY, EPISODE_STEPS, PROGRESS_REWARD, STALL_METRES, STALL_STEPS, STEER_CHANGE_COST,
                  F1VecEnv)
from .extras import Days, Flags
from .passing import Passes
from .rules import RuleDriver
from .stages import racing_rewards, solo_share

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


class RacingEpisodes:
    """Cars 0..RACERS-1 are the first race, and so on. A car that ends its run joins its race again near another car;
    after `episode_steps` a race starts anew elsewhere."""

    def __init__(self, track: str, n_cars: int, rng, car: str = CORRECTED, episode_steps: int = EPISODE_STEPS,
                 racers: int = RACERS, rivals: int = 1, extras: tuple[str, ...] = (), randomise: bool = False,
                 race_focus: bool = False):
        if n_cars % racers:
            raise ValueError(f"{n_cars} cars cannot be split into races of {racers}")
        self.sim = sim = _race_sim(track, n_cars, car, int(rng.integers(2**31)))
        self.rng, self.episode_steps, self.racers = rng, episode_steps, racers
        self.randomise, self.race_focus = randomise, race_focus
        self._grip_scale, self._drag_scale = np.ones(n_cars), np.ones(n_cars)
        self.sky = next(e for e in sim.effects if isinstance(e, Sky))
        self.race, self.present = np.arange(n_cars) // racers, np.ones(n_cars, dtype=bool)
        self._length = np.full(n_cars, sim.tracks[0].length)
        self.sections, self._row = Sections(n_cars, [sim.tracks[0].length], 2), np.zeros(n_cars, dtype=np.int64)
        self._line = _line_offsets(track, sim)
        self.steps, self.stalled = np.zeros((2, n_cars), dtype=np.int64)
        self.last_steer, self.last_pedal = np.zeros(n_cars), np.zeros(n_cars)
        self.clock = rng.integers(0, episode_steps // 2, n_cars // racers)  # races do not all end at once
        self._placed, self._touching, self._started = np.zeros((3, n_cars), dtype=bool)
        self._slots, self._wear = np.zeros(n_cars, dtype=np.int64), np.zeros(n_cars)
        self.hits, self.passes = np.zeros((2, n_cars), dtype=np.int64)
        self._passes = Passes(n_cars // racers, racers)
        self.solo_share, self.rewards_share = 0.0, 1.0  # see stages.py; as set here, all of it is racing
        self._from_grid, self._grid = np.zeros(n_cars // racers, dtype=np.int64) - 1, starting_grid(sim.tracks[0], GRID_FROM + racers)
        self.crashes = np.zeros(int(self._length[0] / BIN_M) + 1)
        by_rules = np.arange(n_cars) % racers >= racers - rivals
        self.mine, self._rivals = np.flatnonzero(~by_rules), np.flatnonzero(by_rules)
        self._row[self._rivals] = 1  # their times are not the learner's
        self.cockpit = Cockpit(sim, extras)
        self.days = Days(self.sky, rng) if "weather" in extras else None
        self.flags = Flags(sim, self.race, rng) if "flags" in extras else None
        self.past = None    # an older version of the learner, which drives some of the rivals; see `remember`
        self._by_past = np.zeros(n_cars, dtype=bool)
        self.rules = RuleDriver(self) if rivals else None

    def observe(self, cars=None) -> np.ndarray:
        seen = look(self.sim, self.race, self.present, self.sections, cars)
        if not self.cockpit.extras:
            return seen
        free = np.full(self.sim.n_cars, np.inf)
        limits = (free, free, np.isnan(free)) if self.flags is None else (self.flags.limit, self.flags.ahead, self.flags.no_passing)
        further = self.cockpit.look(*limits)
        return np.column_stack([seen, further if cars is None else further[cars]])

    def spawn(self, c: int) -> None:
        sim, rng, first = self.sim, self.rng, self._from_grid[self.race[c]]
        standing = first >= 0 and not self._started[c]
        sim.fit(c, fuel=float(rng.uniform(*(2.0, 100.0) if self.randomise else FUEL_KG)),
                compound=self.days.tyre(DRY) if self.days else str(rng.choice(DRY)))
        if standing:
            slot = first + self._slots[c]
            sim.place(c, self._grid.s[slot], self._grid.lateral[slot])
        else:
            s, mate = self._free_place(c)
            right, left = sim.tracks[0].widths_at(s)
            speed = sim.safe_speed(c, s) * rng.uniform(0.5, 0.9)
            if mate is not None:
                speed = min(sim.v[mate] * rng.uniform(*JOIN_SPEED), sim.safe_speed(c, s) * 0.9)
            sim.place(c, s, rng.uniform(-0.4 * right, 0.4 * left), speed, rng.normal(0, 0.02))
            worn = rng.uniform(0.0, 0.95 if self.randomise else MOST_WORN)
            sim.condition.wear_in(c, *np.clip(worn + rng.normal(0, 0.05, 2), 0.0, 1.0))
        if self.randomise:
            self._grip_scale[c] = rng.uniform(0.90, 1.10)
            self._drag_scale[c] = rng.uniform(0.95, 1.05)
            sim.cond[c, COND["grip_front"]] = sim.cond[c, COND["grip_rear"]] = self._grip_scale[c]
        if c in self._rivals:
            self.rules.pace[c] = rng.uniform(*RIVAL_PACE)
            self._by_past[c] = self.past is not None and rng.random() < PAST_SHARE
        self.cockpit.usual(np.array([c]))
        self.sections.restart(c)
        self._passes.forget(np.array([c]))
        self.steps[c] = self.stalled[c] = self.last_steer[c] = self.last_pedal[c] = 0
        self._placed[c] = self._started[c] = True
        self._wear[c] = self._worn()[c]

    def begin(self) -> None:
        """All races start anew now."""
        if self.rules:
            self.rules()  # an answer shown before belongs to the old places
        self._placed[:] = False
        self._new_race(np.arange(len(self.clock)))
        for c in range(self.sim.n_cars):
            self.spawn(c)

    def reseed(self, rng) -> None:
        self.rng = rng
        for part in (self.days, self.flags):
            if part:
                part._rng = rng

    def forget(self) -> None:
        """Nothing remembered of earlier laps, crashes, passes and contacts, for an exam that is always the same."""
        self.sky.resurface()
        if self.days:
            self.days.dry()
        if self.flags:
            self.flags.clear()
        self.sections.best[:] = self.sections.last[:] = np.nan
        self.sections.restart(np.arange(self.sim.n_cars))
        self.crashes[:], self.hits[:], self.passes[:], self._touching[:] = 0.0, 0, 0, False
        self.steps[:], self.stalled[:], self.last_steer[:], self.last_pedal[:], self._wear = 0, 0, 0.0, 0.0, self._worn()

    def _new_race(self, races: np.ndarray) -> None:
        """Where the next start of these races is: on the grid, in a drawn order, or somewhere on the road."""
        from_grid = RACE_FOCUS_FROM_GRID if self.race_focus else FROM_GRID
        for r in races:
            cars = np.flatnonzero(self.race == r)
            self._from_grid[r] = self.rng.integers(GRID_FROM) if self.rng.random() < from_grid else -1
            self._slots[cars], self._started[cars] = self.rng.permutation(self.racers), False
            self.present[cars] = not (self.solo_share and self.rng.random() < self.solo_share)
        self.clock[races] = 0
        if 0 in races:
            (self.days.new if self.days else self.sky.resurface)(self.rng.uniform(*RUBBER), self.rng.uniform(*MARBLES))

    def _free_place(self, c: int) -> tuple[float, int | None]:
        """Shortly ahead of or behind another car of the race, and which; or anywhere if it has none yet or is too crowded."""
        mates = np.flatnonzero((self.race == self.race[c]) & self._placed & self.present & (np.arange(len(self.race)) != c))
        length, rng = self._length[c], self.rng
        near_m = RACE_FOCUS_NEAR_M if self.race_focus else NEAR_M
        for _ in range(TRIES if len(mates) else 0):
            mate = rng.choice(mates)
            s = (self.sim.s[mate] + rng.choice([-1, 1]) * rng.uniform(*near_m)) % length
            if (np.abs(_wrapped(self.sim.s[mates] - s, length)) > CLEAR_M).all():
                return float(s), mate
        if self.crashes.sum() >= 1.0 and rng.random() < PRACTICE:
            there = rng.choice(len(self.crashes), p=self.crashes / self.crashes.sum()) * BIN_M
            return float((there - rng.uniform(*PRACTICE_M)) % length), None
        return float(rng.uniform(0, length)), None

    def _worn(self) -> np.ndarray:
        state = self.sim.condition.state
        return 0.5 * (state.wear_front + state.wear_rear)

    def step(self, actions):
        """(reward, terminated, truncated) per car. `actions` for `mine` only. Call `spawn` for every car that ended before
        the next step."""
        sim, given = self.sim, np.clip(actions, -1, 1)
        actions = np.zeros((sim.n_cars, action_size(self.cockpit.extras)))
        if self.rules:
            actions[:, :2] = self.rules()
        if (old := np.flatnonzero(self._by_past)).size:
            actions[old] = np.clip(self.past(self.observe(old)), -1, 1)
        actions[self.mine] = given
        self.cockpit.switch(actions, np.flatnonzero(self._by_past | np.isin(np.arange(sim.n_cars), self.mine)))
        actions = actions[:, :2]
        if self.flags:
            self.flags.update()
        gaps = self._gaps()
        self._surround(gaps)
        gained = sim.step(actions)
        severity, ran_into = self._touch()
        touch = severity > 0
        self.steps += 1
        self.clock += 1
        self.stalled = np.where(gained < STALL_METRES, self.stalled + 1, 0)
        terminated = lost(sim) | (self.stalled >= STALL_STEPS) | (severity > HARD_HIT)
        over = self.clock >= self.episode_steps
        if self.days and over[0]:  # the weather changes for all of them, so nobody is left on the wrong tyres
            over[:] = True
        truncated = over[self.race] & ~terminated
        reward = (PROGRESS_REWARD * gained - CRASH_PENALTY * terminated - OFF_COST * sim.off
                  - STEER_CHANGE_COST * np.abs(actions[:, 0] - self.last_steer)
                  - CONTACT_COST * touch * np.where(self._touching, STILL_TOUCHING, 1.0) * np.where(ran_into, 1.0, 1 / 3)
                  + self.rewards_share * (self._for_places(gaps) + self._for_time() - self._for_line() - WEAR_COST * self._more_wear()))
        if self.race_focus:
            reward = (reward - PEDAL_CHANGE_COST * np.abs(actions[:, 1] - self.last_pedal)
                      + self.rewards_share * self._for_racing(self._gaps(), touch))
        if self.flags:
            reward -= self.flags.cost()
        self.last_steer = actions[:, 0].astype(float)
        self.last_pedal = actions[:, 1].astype(float)
        self.hits += touch & ~self._touching
        self._touching = touch
        self._note_crashes(terminated)
        self._placed[terminated | truncated | over[self.race]] = False
        self._new_race(np.flatnonzero(over))
        return reward, terminated, truncated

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
        return _wrapped(s[:, None, :] - s[:, :, None], self._length[0])

    def _surround(self, gaps: np.ndarray) -> None:
        sim = self.sim
        drag, down = wake_effect(sim.s, sim.lateral, self.race, self.present, self._length, ERAS["2025"])
        sim.cond[:, COND["drag"]] = drag * self._drag_scale
        sim.cond[:, COND["lift_front"]] = sim.cond[:, COND["lift_rear"]] = down
        if self.racers == 1:  # alone, as in qualifying: free to use
            sim.drs_allowed[:] = True
            return
        reach = DRS_S * np.maximum(sim.v, 1.0).reshape(-1, self.racers, 1)
        sim.drs_allowed[:] = ((gaps > 0) & (gaps < reach)).any(axis=2).ravel() | ~self.present

    def _touch(self) -> tuple[np.ndarray, np.ndarray]:
        """Closing speed of each car's contact, and whether it was the one that ran into the other."""
        sim, car, n = self.sim, self.sim.car, self.sim.n_cars
        new = resolve_contacts(sim.x, sim.y, sim.heading, sim.v, sim.vy, sim.yaw_rate, sim.mass, np.full(n, car.yaw_inertia),
                               np.full(n, car.length), np.full(n, car.width), self.race, self.present, sim.s, self._length, sim.dt)
        slowed = new.vx < sim.v
        for c in np.flatnonzero(new.severity > 0):
            sim.x[c], sim.y[c], sim.v[c], sim.vy[c], sim.yaw_rate[c] = (a[c] for a in new[:5])
            sim.relocate(c)
        return new.severity, slowed

    def _for_places(self, before: np.ndarray) -> np.ndarray:
        """A pass counts once it was held (passing.py). Where passing is forbidden it costs at once, and none is won."""
        shape = (-1, self.racers)
        seen = before, self._gaps(), self.sim.off.reshape(shape), self.present.reshape(shape)
        settled = self._passes.update(*seen).ravel()
        self.passes += np.maximum(settled, 0)
        if self.flags and (slow := self.flags.no_passing).any():
            settled = np.where(slow, -Passes.made(*seen).sum(axis=2).ravel(), settled)
        pass_reward = RACE_FOCUS_PASS_REWARD if self.race_focus else PASS_REWARD
        return pass_reward * settled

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

    def _for_line(self) -> np.ndarray:
        sim = self.sim
        reach = ALONE_S * np.maximum(sim.v, 10.0).reshape(-1, self.racers, 1)
        others = ~np.eye(self.racers, dtype=bool)
        alone = ~((np.abs(self._gaps()) < reach) & others).any(axis=2).ravel() | ~self.present
        away = np.abs(sim.lateral - self._line[sim.near])
        return LINE_COST * alone * np.clip(away - LINE_FREE_M, 0.0, LINE_MOST_M)


class RacingVecEnv(F1VecEnv):
    """Races on several circuits for the learners: the same number of cars on each, all seen as one row of cars."""

    def __init__(self, tracks, n_envs: int, car: str = CORRECTED, seed=0, episode_steps: int = EPISODE_STEPS,
                 racers: int = RACERS, extras: tuple[str, ...] = (), randomise: bool = False,
                 race_focus: bool = False):
        """`seed`: a number, or a list with the seed of each circuit."""
        learners = racers - 1
        if n_envs % (len(tracks) * learners):
            raise ValueError(f"{n_envs} cars do not fill races with {learners} learners on {len(tracks)} circuits")
        each, seeds = n_envs // len(tracks), seed if isinstance(seed, list) else np.random.SeedSequence(seed).spawn(len(tracks))
        self.fields = [RacingEpisodes(track, each // learners * racers, np.random.default_rng(s), car, episode_steps, racers,
                                      extras=extras, randomise=randomise, race_focus=race_focus)
                       for track, s in zip(tracks, seeds)]
        self._each, self._returns, self.render_mode = each, np.zeros(n_envs), None
        self._actions_each = action_size(extras)
        space = gym.spaces.Box(-5.0, 5.0, (sight_size(car) + extra_size(extras),), np.float32)
        super(F1VecEnv, self).__init__(n_envs, space, gym.spaces.Box(-1.0, 1.0, (self._actions_each,), np.float32))

    def remember(self, policy) -> None:
        """`policy`: a frozen version of the learner, for some of the rivals."""
        for field in self.fields:
            field.past = policy

    def grow(self, progress: float) -> None:
        """`progress`: share of the training time that is used up. Races that begin from now on follow it."""
        for field in self.fields:
            field.solo_share, field.rewards_share = solo_share(progress), racing_rewards(progress)

    def reset(self):
        for field in self.fields:
            clock = field.clock.copy()
            field.begin()
            field.clock[:] = clock
        self._returns[:] = 0
        return np.concatenate([field.observe(field.mine) for field in self.fields])

    def step_wait(self):
        parts = [self._step_field(k, field) for k, field in enumerate(self.fields)]
        obs, reward, done = (np.concatenate(column) for column in list(zip(*parts))[:3])
        return obs, reward.astype(np.float32), done, [info for part in parts for info in part[3]]

    def teacher(self):
        """For the Apprentice: the rules on the racing line, which also keep their distance."""
        switches = np.zeros((self.num_envs, self._actions_each - 2))  # left as they are
        return lambda: np.column_stack([np.concatenate([field.rules.show()[field.mine] for field in self.fields]), switches])

    def _step_field(self, k: int, field: RacingEpisodes):
        mine, returns = field.mine, self._returns[k * self._each:(k + 1) * self._each]  # the second one is a view
        rewards, terminated, truncated = field.step(self._actions[k * self._each:(k + 1) * self._each])
        returns += rewards[mine]
        obs, infos, ended = field.observe(mine), [{} for _ in mine], terminated | truncated
        for i in np.flatnonzero(ended[mine]):
            c = mine[i]
            infos[i] = {"terminal_observation": obs[i].copy(), "TimeLimit.truncated": bool(truncated[c]),
                        "episode": {"r": float(returns[i]), "l": int(field.steps[c]), "t": 0.0}, "off_track": bool(field.sim.off[c])}
            returns[i] = 0
        for c in np.flatnonzero(ended):
            field.spawn(c)
        if (anew := np.flatnonzero(ended[mine])).size:  # the others see who joined one step later
            obs[anew] = field.observe(mine[anew])
        return obs, rewards[mine], ended[mine], infos


def _wrapped(gap, length: float):
    return (gap + length / 2) % length - length / 2


def _race_sim(track: str, n_cars: int, car: str, seed: int) -> BatchSim:
    """The simulation of race/full_race.py, without chance failures: a driver cannot learn anything from those."""
    weather = replace(Weather(), altitude=FACTS[track].altitude_m)
    effects = [e for e in all_effects(weather, seed, car == CORRECTED) if not isinstance(e, Damage)]
    sim = BatchSim([track], n_cars, race_car(car, track, weather.density), wearing=True, effects=effects)
    sim.free_drive = True
    if car == CORRECTED:
        next(e for e in sim.effects if isinstance(e, PowerUnit)).set_mode(slice(None), ers="race")
    return sim


def _line_offsets(track: str, sim: BatchSim) -> np.ndarray:
    """m left of the centreline of the racing line, at every station of the road."""
    line = plan_for(track, sim.car, fast=True, world=World.of(sim)).line
    order = np.argsort(line.station_s)
    return np.interp(sim.tracks[0].s, line.station_s[order], line.offset[order], period=sim.tracks[0].length)
