"""Gymnasium and Stable-Baselines3 faces of the same BatchSim."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from f1sim.sim.batch import BatchSim, observation_size
from f1sim.sim.dynamics import COND
from f1sim.sim.expert import ExpertDriver

PROGRESS_REWARD = 0.02     # per metre of lap progress
CRASH_PENALTY = 2.0        # on leaving the track
STEER_CHANGE_COST = 0.01   # discourages twitching the wheel
STALL_STEPS = 60           # 3 s without moving ends the episode
STALL_METRES = 0.1
EPISODE_STEPS = 1200       # 60 s

ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)


def observation_space(car) -> gym.spaces.Box:
    return gym.spaces.Box(-5.0, 5.0, (observation_size(car),), np.float32)


class Episodes:
    """Reward, termination and random spawns, shared by both environments."""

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


class F1Env(gym.Env):
    """Single-car environment with the standard Gymnasium API."""

    metadata = {"render_modes": []}
    action_space = ACTION_SPACE

    def __init__(self, track: str = "Spielberg", car="f1", episode_steps: int = EPISODE_STEPS):
        self.observation_space = observation_space(car)
        self._episodes = Episodes([track], 1, car, episode_steps, self.np_random)
        self.sim = self._episodes.sim

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._episodes.rng = self.np_random
        self._episodes.spawn(0, options)
        return self.sim.observe()[0], self._info()

    def step(self, action):
        reward, terminated, truncated = self._episodes.step(np.asarray(action)[None])
        return self.sim.observe()[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), self._info()

    def _info(self):
        return {"off_track": bool(self.sim.off[0]), "laps": int(self.sim.laps[0]),
                "last_lap_s": float(self.sim.last_lap[0]) if self.sim.laps[0] else None,
                "speed": float(self.sim.v[0])}


class F1VecEnv(VecEnv):
    """Many cars for Stable-Baselines3, stepped together in one process."""

    def __init__(self, tracks, n_envs: int, car="f1", seed: int = 0, episode_steps: int = EPISODE_STEPS,
                 randomise: bool = False):
        self.episodes = Episodes(tracks, n_envs, car, episode_steps, np.random.default_rng(seed), randomise=randomise)
        self.sim = self.episodes.sim
        self._returns = np.zeros(n_envs)
        self.render_mode = None
        super().__init__(n_envs, observation_space(car), ACTION_SPACE)

    def reset(self):
        for c in range(self.num_envs):
            self.episodes.spawn(c)
        self._returns[:] = 0
        return self.sim.observe()

    def teacher(self):
        """What the Apprentice learns from: a function that gives the expert's action for every car."""
        return ExpertDriver(self.sim).act

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        reward, terminated, truncated = self.episodes.step(self._actions)
        self._returns += reward
        obs, infos = self.sim.observe(), [{} for _ in range(self.num_envs)]
        done = terminated | truncated
        if done.any():
            for c in np.flatnonzero(done):
                infos[c] = {"terminal_observation": obs[c].copy(), "TimeLimit.truncated": bool(truncated[c]),
                            "episode": {"r": float(self._returns[c]), "l": int(self.episodes.steps[c]), "t": 0.0},
                            "off_track": bool(self.sim.off[c])}
                self.episodes.spawn(c)
                self._returns[c] = 0
            restarted = np.flatnonzero(done)
            obs[restarted] = self.sim.observe(restarted)
        return obs, reward.astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("all cars live in one object; call it directly")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
