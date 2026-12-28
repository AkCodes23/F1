"""PPO that starts as the expert's pupil.

First part of the time budget: the cars drive, at first mostly by the expert's actions and later mostly by
the pupil's own, and the pupil learns what the expert would have done in every situation it got into. Then
it goes on by itself with ordinary PPO and may become faster than its teacher. Lessons use up the same time
budget as everything else. The finished driver is a plain network: it does not need the expert.
"""
from __future__ import annotations

import numpy as np
import torch

from .quick_ppo import QuickPPO
from .upgrades import track_inputs

BLOCK_STEPS = 128       # simulation steps between rounds of studying
REMEMBERED_BLOCKS = 40
STUDY_BATCHES, STUDY_BATCH = 64, 1024
STUDY_RATE = 1e-3
OWN_STEERING = 0.9      # share of cars driven by the pupil at the end of the lessons
WOBBLE = 0.1            # noise on the actions, so that lessons include getting back on the line


class Apprentice(QuickPPO):
    def __init__(self, *args, lesson_share: float = 0.1, log_std: float = -2.0, **kwargs):
        self.lesson_share, self.log_std = lesson_share, log_std
        self.taught = False     # lessons are over
        super().__init__(*args, **kwargs)

    def learn(self, total_timesteps, callback=None, reset_num_timesteps=False, **kwargs):
        if not self.taught and not self.teach(callback.budget):
            return self
        return super().learn(total_timesteps, callback, reset_num_timesteps=False, **kwargs)

    def teach(self, budget) -> bool:
        """Lessons, for `lesson_share` of the budget. False if that used it up."""
        env, teacher = self.env, self.env.unwrapped.teacher()
        rng, optimiser = np.random.default_rng(self.seed), torch.optim.Adam(self.policy.parameters(), lr=STUDY_RATE)
        obs, blocks = env.reset(), []
        while budget.progress < self.lesson_share:
            own = rng.random(env.num_envs) < OWN_STEERING * budget.progress / self.lesson_share
            block = []
            for _ in range(BLOCK_STEPS):
                if not budget(self, self.num_timesteps):
                    return False
                shown = teacher()
                action = np.where(own[:, None], self.predict(obs, deterministic=True)[0], shown)
                fresh, reward, done, _ = env.step(np.clip(action + rng.normal(0, WOBBLE, action.shape), -1, 1))
                track_inputs(self.policy, fresh)  # only where the inputs are normalised (--upgraded)
                block.append((obs, shown, reward, done))
                obs, self.num_timesteps = fresh, self.num_timesteps + env.num_envs
            blocks = (blocks + [self._prepare(block, obs)])[-REMEMBERED_BLOCKS:]
            self._study(blocks, optimiser, rng)
        with torch.no_grad():
            self.policy.log_std.fill_(self.log_std)  # explore close to what it was taught
        self.taught = True
        return True

    def _prepare(self, block, last_obs) -> tuple[torch.Tensor, ...]:
        obs, shown, reward, done = (np.array(a) for a in zip(*block))
        with torch.no_grad():
            beyond = self.policy.predict_values(torch.as_tensor(last_obs, device=self.device)).cpu().numpy()[:, 0]
        returns = returns_of(reward, done, beyond, self.gamma)
        return tuple(torch.as_tensor(a.reshape(-1, *a.shape[2:]), dtype=torch.float32, device=self.device)
                     for a in (obs, shown, returns))

    def _study(self, blocks, optimiser, rng) -> None:
        for _ in range(STUDY_BATCHES):
            obs, shown, returns = blocks[rng.integers(len(blocks))]
            pick = torch.as_tensor(rng.integers(len(obs), size=STUDY_BATCH))
            distribution = self.policy.get_distribution(obs[pick]).distribution
            copying = (distribution.mean - shown[pick]).square().mean()
            judging = (self.policy.predict_values(obs[pick])[:, 0] - returns[pick]).square().mean()
            optimiser.zero_grad()
            (copying + judging / (1 + returns[pick].var())).backward()
            optimiser.step()


def returns_of(reward: np.ndarray, done: np.ndarray, beyond: np.ndarray, gamma: float) -> np.ndarray:
    """Discounted sum of rewards from each step on, (steps, cars). `beyond`: the value after the last step."""
    out, ahead = np.zeros(reward.shape), beyond
    for t in reversed(range(len(reward))):
        ahead = reward[t] + gamma * ahead * ~done[t]
        out[t] = ahead
    return out
