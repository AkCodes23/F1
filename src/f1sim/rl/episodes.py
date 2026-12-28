"""Reward, endings and new starts of cars that drive alone. Without the learning libraries, which every process of an
environment would otherwise hold in memory (workers.py)."""
from __future__ import annotations

import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND

PROGRESS_REWARD = 0.02     # per metre of lap progress
CRASH_PENALTY = 2.0        # on leaving the track
STEER_CHANGE_COST = 0.01   # discourages twitching the wheel
STALL_STEPS = 60           # 3 s without moving ends the episode
STALL_METRES = 0.1
EPISODE_STEPS = 1200       # 60 s


class Episodes:
    """Reward, termination and random spawns, shared by both environments of env.py."""

    def __init__(self, tracks, n_cars, car, episode_steps, rng, randomise: bool = False):
        self.sim = BatchSim(tracks, n_cars, car)
        self.rng, self.episode_steps, self.randomise = rng, episode_steps, randomise
        self.steps = np.zeros(n_cars, dtype=np.int64)
        self.stalled = np.zeros(n_cars, dtype=np.int64)
        self.last_steer = np.zeros(n_cars)

    def spawn(self, c: int, options: dict | None = None) -> None:
        """Anywhere on a random circuit, at a speed the car can survive, unless `options` says otherwise."""
        sim, rng, options = self.sim, self.rng, options or {}
        sim.track_id[c] = rng.integers(len(sim.tracks))
        s = options.get("s", rng.uniform(0, sim.tracks[sim.track_id[c]].length))
        top = 0.98 if self.randomise else 0.9
        speed = options.get("speed", sim.safe_speed(c, s) * rng.uniform(0.0, top))
        right, left = sim.tracks[sim.track_id[c]].widths_at(s)
        jitter = 0.0 if "s" in options else 1.0
        sim.place(c, s, jitter * rng.uniform(-0.5 * right, 0.5 * left), speed, jitter * rng.normal(0, 0.03))
        if self.randomise and sim.car.dynamic:
            grip = rng.uniform(0.90, 1.10)
            sim.cond[c, COND["grip_front"]] = sim.cond[c, COND["grip_rear"]] = grip
            sim.cond[c, COND["drag"]] = rng.uniform(0.95, 1.05)
        self.steps[c] = self.stalled[c] = self.last_steer[c] = 0

    def step(self, actions):
        actions = np.clip(actions, -1, 1)
        gained = self.sim.step(actions)
        self.steps += 1
        self.stalled = np.where(gained < STALL_METRES, self.stalled + 1, 0)
        terminated = self.sim.off | (self.stalled >= STALL_STEPS)
        truncated = ~terminated & (self.steps >= self.episode_steps)
        reward = (PROGRESS_REWARD * gained - CRASH_PENALTY * terminated
                  - STEER_CHANGE_COST * np.abs(actions[:, 0] - self.last_steer))
        self.last_steer = actions[:, 0].astype(float)
        return reward, terminated, truncated
