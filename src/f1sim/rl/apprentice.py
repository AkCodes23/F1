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
from .recorded import Recorded, ready
from .upgrades import track_inputs

BLOCK_STEPS = 128       # simulation steps between rounds of studying
REMEMBERED_BLOCKS = 40
STUDY_BATCHES, STUDY_BATCH = 64, 1024
STUDY_RATE = 1e-3
OWN_STEERING = 0.9      # share of cars driven by the pupil at the end of the lessons
KEPT_BLOCKS = 8         # the last ones, for `keep_lessons`
SETTLE_SHARE = 0.01     # of the budget after the lessons: only the critic learns, which until then has judged the expert's driving
RATE_STEP, LEAST_RATE = 1.3, 0.01
WOBBLE = 0.1            # noise on the actions, so that lessons include getting back on the line


class Apprentice(QuickPPO):
    def __init__(self, *args, lesson_share: float = 0.1, log_std: float = -3.0, keep_lessons: float = 0.0, **kwargs):
        """`keep_lessons`: weight of the lessons in ordinary learning afterwards. It falls to 0 at half of the time, so that the
        pupil can still become faster than its teacher. Without it the Apprentice has forgotten half of its circuits [E]."""
        self.lesson_share, self.log_std, self.keep_lessons = lesson_share, log_std, keep_lessons
        self._blocks, self._budget = [], None
        self.switch_log_std = None
        self.least_kept = 0.0   # share of `keep_lessons` that stays after half time
        self.taught = False     # lessons are over
        self.settling = False   # ...and only the critic learns
        self.rate_share = 1.0   # of the learning rate of the plan
        super().__init__(*args, **kwargs)

    def learn(self, total_timesteps, callback=None, reset_num_timesteps=False, **kwargs):
        self._budget = getattr(callback, "budget", None)     # none when only the speed is measured
        if not self.taught and not self.teach(callback.budget):
            return self
        return super().learn(total_timesteps, callback, reset_num_timesteps=False, **kwargs)

    def teach(self, budget) -> bool:
        """Lessons, for `lesson_share` of the budget. False if that used it up."""
        env, teacher = self.env, self.env.unwrapped.teacher()
        rng, optimiser = np.random.default_rng(self.seed), torch.optim.Adam(self.policy.parameters(), lr=STUDY_RATE)
        env.unwrapped.lessons(True)
        obs, blocks = env.reset(), []
        on = self.recorded and self.device.type == "cuda"
        if on:
            ready(optimiser, self.device)
        study = Recorded(lambda *batch: self._study_batch(optimiser, *batch), on)
        while budget.progress < self.lesson_share:
            own = rng.random(env.num_envs) < OWN_STEERING * budget.progress / self.lesson_share
            block, cut = [], []     # the second: runs that only ran out of time, and what those cars saw last
            for _ in range(BLOCK_STEPS):
                if not budget(self, self.num_timesteps):
                    return False
                shown = teacher()
                action = np.where(own[:, None], self.predict(obs, deterministic=True)[0], shown)
                fresh, reward, done, infos = env.step(np.clip(action + rng.normal(0, WOBBLE, action.shape), -1, 1))
                track_inputs(self.policy, fresh)  # only where the inputs are normalised (--upgraded)
                cut += [(len(block), c, infos[c]["terminal_observation"]) for c in np.flatnonzero(done) if infos[c].get("TimeLimit.truncated")]
                block.append((obs, shown, reward, done))
                obs, self.num_timesteps = fresh, self.num_timesteps + env.num_envs
            blocks = (blocks + [self._prepare(block, obs, cut)])[-REMEMBERED_BLOCKS:]
            self._study(blocks, study, rng)
        with torch.no_grad():
            self.policy.log_std[:2] = self.log_std      # explore close to what it was taught
            self.policy.log_std[2:] = self.log_std if self.switch_log_std is None else self.switch_log_std   # the teacher never touches a switch
        self.taught = self.settling = True
        env.unwrapped.lessons(False)
        self._blocks = blocks[-KEPT_BLOCKS:] if self.keep_lessons else []
        return True

    def train(self) -> None:
        if not self.settling:
            return self._learn_a_round()
        self.settling = self._budget is not None and self._budget.progress < self.lesson_share + SETTLE_SHARE
        acting = [weights for name, weights in self.policy.named_parameters() if "value" not in name]
        for weights in acting:
            weights.requires_grad_(not self.settling)
        self._parts = None      # a recording goes with the weights that learned when it was made
        self._learn_a_round()

    def _learn_a_round(self) -> None:
        """With a learning rate that finds its own size. At a fixed one, drivers that were good after their lessons slid slowly back."""
        before = self._n_updates
        super().train()
        rounds = self._n_updates - before
        if rounds <= self.n_epochs // 2:        # stopped early, because the driver had changed too much
            self.rate_share = max(self.rate_share / RATE_STEP, LEAST_RATE)
        elif rounds >= self.n_epochs:
            self.rate_share = min(self.rate_share * RATE_STEP, 1.0)

    def _update_learning_rate(self, optimizers) -> None:
        super()._update_learning_rate(optimizers)
        for group in optimizers.param_groups:
            group["lr"] *= self.rate_share

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_blocks", "_budget"]

    def _lesson(self) -> tuple[torch.Tensor, ...]:
        if not self._blocks or self._budget is None:
            return ()
        weight = self.keep_lessons * max(1 - (self._budget.progress - self.lesson_share) / max(0.5 - self.lesson_share, 1e-9), self.least_kept)
        if not weight:
            self._blocks = []
            return ()
        obs, shown, _ = self._blocks[np.random.randint(len(self._blocks))]
        pick = torch.randint(len(obs), (STUDY_BATCH,), device=self.device)
        return obs[pick], shown[pick], torch.as_tensor(weight, dtype=torch.float32, device=self.device)

    def _forgotten(self, obs, shown, weight) -> torch.Tensor:
        return weight * (self.policy.get_distribution(obs).distribution.mean - shown).square().mean()

    def _prepare(self, block, last_obs, cut) -> tuple[torch.Tensor, ...]:
        """`cut`: (step, car, what it saw last) of runs that only ran out of time. They would have gone on, a crash would not."""
        obs, shown, reward, done = (np.array(a) for a in zip(*block))
        ends = np.array([*last_obs, *(seen for _, _, seen in cut)], dtype=np.float32)
        with torch.no_grad():
            worth = self.policy.predict_values(torch.as_tensor(ends, device=self.device)).cpu().numpy()[:, 0]
        beyond, later = np.split(worth, [len(last_obs)])
        for (step, car, _), value in zip(cut, later):
            reward[step, car] += self.gamma * value
        returns = returns_of(reward, done, beyond, self.gamma)
        return tuple(torch.as_tensor(a.reshape(-1, *a.shape[2:]), dtype=torch.float32, device=self.device)
                     for a in (obs, shown, returns))

    def _study(self, blocks, study, rng) -> None:
        for _ in range(STUDY_BATCHES):
            obs, shown, returns = blocks[rng.integers(len(blocks))]
            pick = torch.as_tensor(rng.integers(len(obs), size=STUDY_BATCH), device=self.device)
            study(obs[pick], shown[pick], returns[pick])

    def _study_batch(self, optimiser, obs, shown, returns) -> None:
        distribution = self.policy.get_distribution(obs).distribution
        copying = (distribution.mean - shown).square().mean()
        judging = (self.policy.predict_values(obs)[:, 0] - returns).square().mean()
        optimiser.zero_grad()
        (copying + judging / (1 + returns.var())).backward()
        optimiser.step()


def returns_of(reward: np.ndarray, done: np.ndarray, beyond: np.ndarray, gamma: float) -> np.ndarray:
    """Discounted sum of rewards from each step on, (steps, cars). `beyond`: the value after the last step."""
    out, ahead = np.zeros(reward.shape), beyond
    for t in reversed(range(len(reward))):
        ahead = reward[t] + gamma * ahead * ~done[t]
        out[t] = ahead
    return out
