"""PPO of Stable-Baselines3 with a leaner learning round: the same sums on the same samples, with less copying.

The original cuts every batch out of numpy arrays and sends it to the learning device by itself, and waits for the device
five times a batch to write a log that no training here reads. Here all experience goes over once, and the only answer that is
waited for is the one that decides about stopping early. On a graphics card that waiting is most of the time of networks this small.
There, each batch is also recorded once and repeated (recorded.py). On processors with matrix units the hidden layers
are worked out in 16-bit floats while learning; the last layers, the weights and all driving stay in 32.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer

from .recorded import Recorded, ready, set_rate


class QuickPPO(PPO):
    recorded = False    # set by algorithms.py, on a graphics card
    half = False        # set by algorithms.py, on a processor with matrix units

    def __init__(self, *args, **kwargs):
        self._parts, self.gradient = None, None     # the second: length of the last gradient, for health.py
        with warnings.catch_warnings():     # "primarily intended to run on the CPU": true of the original, see above
            warnings.filterwarnings("ignore", message="You are trying to run")
            super().__init__(*args, **kwargs)

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_parts", "gradient"]

    def set_parameters(self, *args, **kwargs) -> None:
        super().set_parameters(*args, **kwargs)
        self._parts = None      # a recording would go on with the old memory of the optimiser

    def _update_learning_rate(self, optimizers) -> None:
        rate = self.lr_schedule(self._current_progress_remaining)
        for optimiser in optimizers if isinstance(optimizers, list) else [optimizers]:
            set_rate(optimiser, rate)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        if self._parts is None:
            on = self.recorded and self.device.type == "cuda"
            if on:
                ready(self.policy.optimizer, self.device)
            self._parts = {}, on
            self.gradient = torch.zeros((), device=self.device)
        steps, on = self._parts
        self._update_learning_rate(self.policy.optimizer)
        clip = torch.as_tensor(self.clip_range(self._current_progress_remaining), dtype=torch.float32, device=self.device)
        experience = self._experience()
        for _ in range(self.n_epochs):
            order = torch.as_tensor(np.random.permutation(len(experience[0])), device=self.device)  # the draw of the original
            for picked in order.split(self.batch_size):
                size = len(picked)
                if size not in steps:   # the gradients of a recording lie in its own memory, so each has its own second half
                    steps[size] = Recorded(self._judge, on), Recorded(self._improve, on)
                judge, improve = steps[size]
                moved = judge(clip, *(column[picked] for column in experience), *self._lesson())
                if self.target_kl is not None and moved.item() > 1.5 * self.target_kl:
                    self._n_updates += 1
                    return
                improve()
            self._n_updates += 1

    def _judge(self, clip, scaled, actions, old_log_prob, advantage, returns, *lesson) -> torch.Tensor:
        """Works out the gradients of one batch. Returns how far the policy has moved since the experience was gathered."""
        values, log_prob, entropy = self._rate(scaled, actions)
        log_ratio = log_prob - old_log_prob
        if self.normalize_advantage and len(scaled) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        ratio = log_ratio.exp()
        gain = torch.min(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)).mean()
        loss = -gain - self.ent_coef * entropy.mean() + self.vf_coef * F.mse_loss(returns, values.flatten())
        self.policy.optimizer.zero_grad(set_to_none=True)
        (loss + self._forgotten(*lesson) if lesson else loss).backward()
        return ((ratio.detach() - 1) - log_ratio.detach()).mean()

    def _rate(self, scaled, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What `evaluate_actions` of the policy answers, from inputs that are scaled already."""
        policy = self.policy
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.half):
            to_act, to_judge = policy.mlp_extractor(scaled)
        chances = policy._get_action_dist_from_latent(to_act.float())
        return policy.value_net(to_judge.float()), chances.log_prob(actions), chances.entropy()

    def _improve(self) -> None:
        self.gradient.copy_(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm))
        self.policy.optimizer.step()

    def _lesson(self) -> tuple[torch.Tensor, ...]:
        """What the Apprentice adds to a batch."""
        return ()

    def _experience(self) -> tuple[torch.Tensor, ...]:
        """The last rollout as flat columns on the learning device: car after car, as the original lays it out.
        The scaling of the inputs stands still while learning, so it is done here, once."""
        kept = self.rollout_buffer
        flat = (RolloutBuffer.swap_and_flatten(a) for a in (kept.observations, kept.actions, kept.log_probs, kept.advantages, kept.returns))
        obs, actions, *columns = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in flat)
        with torch.no_grad():
            scaled = self.policy.extract_features(obs)
        return scaled, actions, *(c.flatten() for c in columns)
