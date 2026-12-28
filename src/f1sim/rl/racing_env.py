"""The races of racing.py for Stable-Baselines3."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .env import F1VecEnv
from .racing import RacingFields


def spaces(sizes: tuple[int, int]) -> tuple[gym.spaces.Box, gym.spaces.Box]:
    seen, acts = sizes
    return gym.spaces.Box(-5.0, 5.0, (seen,), np.float32), gym.spaces.Box(-1.0, 1.0, (acts,), np.float32)


class RacingVecEnv(RacingFields, F1VecEnv):
    def __init__(self, tracks, n_envs: int, *args, **options):
        RacingFields.__init__(self, tracks, n_envs, *args, **options)
        self.render_mode = None
        super(F1VecEnv, self).__init__(n_envs, *spaces(self.sizes))
