"""PPO of Stable-Baselines3 with a leaner learning round: the same sums on the same samples, with less copying.

The original cuts every batch out of numpy arrays and sends it to the learning device by itself, and waits for the device
five times a batch to write a log that no training here reads. Here all experience goes over once, and the only answer that is
waited for is the one that decides about stopping early. On a graphics card that waiting is most of the time of networks this small.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer


class QuickPPO(PPO):
    def __init__(self, *args, **kwargs):
        with warnings.catch_warnings():     # "primarily intended to run on the CPU": true of the original, see above
            warnings.filterwarnings("ignore", message="You are trying to run")
            super().__init__(*args, **kwargs)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        obs, actions, old_log_prob, advantages, returns = self._experience()
        parameters, optimiser = list(self.policy.parameters()), self.policy.optimizer
        for _ in range(self.n_epochs):
            order = torch.as_tensor(np.random.permutation(len(obs)), device=self.device)  # the draw of the original
            for picked in order.split(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(obs[picked], actions[picked])
                advantage, log_ratio = advantages[picked], log_prob - old_log_prob[picked]
                if self.normalize_advantage and len(picked) > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                ratio = log_ratio.exp()
                gain = torch.min(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)).mean()
                loss = -gain - self.ent_coef * entropy.mean() + self.vf_coef * F.mse_loss(returns[picked], values.flatten())
                if self.target_kl is not None:
                    with torch.no_grad():
                        moved = ((ratio - 1) - log_ratio).mean()
                    if moved.item() > 1.5 * self.target_kl:
                        self._n_updates += 1
                        return
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
                optimiser.step()
            self._n_updates += 1

    def _experience(self) -> tuple[torch.Tensor, ...]:
        """The last rollout as flat columns on the learning device: car after car, as the original lays it out."""
        kept = self.rollout_buffer
        flat = (RolloutBuffer.swap_and_flatten(a) for a in (kept.observations, kept.actions, kept.log_probs, kept.advantages, kept.returns))
        obs, actions, *columns = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in flat)
        return obs, actions, *(c.flatten() for c in columns)
