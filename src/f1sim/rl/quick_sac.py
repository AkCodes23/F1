"""SAC and TQC of Stable-Baselines3 with leaner learning steps: the same sums on the same samples and random numbers, with less work.

What the originals do for nothing: the driver's loss also works out the gradients of both critics, which are thrown away; batches
are cut out of numpy arrays by one processor; TQC compares every quantile with every target in full; every step writes a log that
no training here reads.
One thing is different: a learner that goes on from a file fills its new memory by driving itself, not with random actions.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib import TQC
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import NStepReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from .normed import NormalisedActor
from .recorded import set_rate


class QuickMemory(NStepReplayBuffer):
    """Draws the samples of the original, but all processors gather them."""

    def _get_samples(self, batch_inds: np.ndarray, env=None) -> ReplayBufferSamples:
        if env is not None:
            return super()._get_samples(batch_inds, env)
        cars = np.random.randint(0, self.n_envs, size=batch_inds.shape)    # the draw of the original
        later = (batch_inds[:, None] + np.arange(self.n_steps)) % self.buffer_size
        rows = later * self.n_envs + cars[:, None]
        # An episode counts up to where it ended, and up to the newest step, whose follower in memory is an old one.
        over = (self.dones.reshape(-1)[rows] != 0) | (self.timeouts.reshape(-1)[rows] != 0) | (later == (self.pos - 1) % self.buffer_size)
        counts = np.concatenate([np.ones((len(rows), 1), bool), ~np.logical_or.accumulate(over[:, :-1], axis=1)], axis=1)
        taken = counts.sum(axis=1)
        powers = self.gamma ** np.arange(self.n_steps, dtype=np.float32)
        reward = (self.rewards.reshape(-1)[rows] * powers * counts).sum(axis=1, keepdims=True)
        last = rows[np.arange(len(rows)), taken - 1]
        crashed = self.dones.reshape(-1)[last] * (1 - self.timeouts.reshape(-1)[last])
        column = lambda a: torch.as_tensor(a.reshape(-1, 1).astype(np.float32), device=self.device)
        return ReplayBufferSamples(
            observations=self._gather(self.observations, rows[:, 0]), actions=self._gather(self.actions, rows[:, 0]),
            next_observations=self._gather(self.next_observations, last), dones=column(crashed), rewards=column(reward),
            discounts=column(self.gamma ** taken.astype(np.float32)))

    def _gather(self, store: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        flat = torch.from_numpy(store).view(self.buffer_size * self.n_envs, -1)
        return flat.index_select(0, torch.from_numpy(rows)).to(self.device)


# What a change of the driver's steering and pedals from one sight to the later one costs, as in FastTD3 (parallel.py). Without it the steering went
# half the way from side to side at every step, and half of the cars off the road a minute. Twice the price made learning slower (8 million steps, one seed).
JUMPS = (0.5, 0.05)


def jumps(mean: torch.Tensor, later: torch.Tensor, costs: tuple[float, ...] | None = None) -> torch.Tensor:
    """`mean`, `later`: what the driver does without chance now and next, `later` only to compare with."""
    costs = costs or JUMPS
    n = len(costs)
    return ((torch.tanh(mean[:, :n]) - torch.tanh(later[:, :n]).detach()).square() @ mean.new_tensor(costs)).mean()


class HeldTries:
    driver_waits = 0    # updates until which only the critic learns, at the start of a stage (parallel.py)
    """Tries are held for 1 to 16 steps, as in FlashSAC (parallel.py): what lasts one step alone changes too little to learn from."""

    _odds, _hold, _noise = torch.arange(1, 17, dtype=torch.float32) ** -2, 0, None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_hold", "_noise"]

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if not self._n_updates and self.num_timesteps < learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        with torch.no_grad():
            self.policy.set_training_mode(False)
            mean, log_std, _ = self.actor.get_action_dist_params(self.policy.obs_to_tensor(self._last_obs)[0])
            if self._hold == 0:
                self._noise, self._hold = torch.randn_like(mean), int(torch.multinomial(self._odds, 1)) + 1
            self._hold -= 1
            action = torch.tanh(mean + log_std.exp() * self._noise).cpu().numpy()
        return action, action


@contextmanager
def _fixed(net: torch.nn.Module):
    """Inside, gradients go through the network but none are worked out for its weights."""
    weights = [p for p in net.parameters() if p.requires_grad]
    for p in weights:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in weights:
            p.requires_grad_(True)


class _Quick(HeldTries):
    """The learning step that both share. `_aim` and `_pull` are what differs in the critics, `_worth` in the driver."""

    NORMALISED_JUMPS = (0.1, 0.01)      # with normalised networks
    half = False        # those learn with matrix products in 16-bit floats; set by algorithms.py on a processor with matrix units

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if isinstance(self.actor, NormalisedActor):
            return super()._sample_action(learning_starts, action_noise, n_envs)
        return super(HeldTries, self)._sample_action(0 if self._n_updates else learning_starts, action_noise, n_envs)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        if self.use_sde or self.ent_coef_optimizer is None:
            return super().train(gradient_steps, batch_size)
        self.policy.set_training_mode(True)
        rate = self.lr_schedule(self._current_progress_remaining)
        for optimiser in (self.actor.optimizer, self.critic.optimizer, self.ent_coef_optimizer):
            set_rate(optimiser, rate)
        if isinstance(self.actor, NormalisedActor):
            for net in (self.actor, self.critic, self.critic_target):
                net.half = self.half
            self._train_normalised(gradient_steps, batch_size)
            self.actor.half = False     # it drives in full precision
            return
        follow, lead = list(self.critic_target.parameters()), list(self.critic.parameters())
        for k in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discount = self.gamma if batch.discounts is None else batch.discounts
            mean, actions, log_prob = self._try(batch.observations)
            log_prob = log_prob.reshape(-1, 1)

            temperature = self.log_ent_coef.detach().exp()
            self._step(self.ent_coef_optimizer, -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean())

            with torch.no_grad():
                later, next_actions, next_log_prob = self._try(batch.next_observations)
                value = self._aim(self.critic_target(batch.next_observations, next_actions)) - temperature * next_log_prob.reshape(-1, 1)
                target = batch.rewards + (1 - batch.dones) * discount * value
            self.critic.optimizer.zero_grad()
            self._pull(self.critic(batch.observations, batch.actions), target)
            self.critic.optimizer.step()

            with _fixed(self.critic):
                worth = self._worth(self.critic(batch.observations, actions))
                self._step(self.actor.optimizer, (temperature * log_prob - worth).mean() + jumps(mean, later))

            if k % self.target_update_interval == 0:
                with torch.no_grad():
                    torch._foreach_lerp_(follow, lead, self.tau)
                    for to, of in zip(self.batch_norm_stats_target, self.batch_norm_stats, strict=True):
                        to.copy_(of)
        self._n_updates += gradient_steps

    def _train_normalised(self, gradient_steps: int, batch_size: int) -> None:
        """FlashSAC's order of things (parallel.py) with the losses of SAC and TQC: every normalisation sees now and later together."""
        follow, lead = list(self.critic_target.parameters()), list(self.critic.parameters())
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size)
            obs, later, size = batch.observations, batch.next_observations, len(batch.rewards)
            temperature = self.log_ent_coef.detach().exp()
            if self._n_updates % 2 == 0 and self._n_updates >= self.driver_waits:
                mean, actions, log_prob = self._try(torch.cat([obs, later]), True)
                log_prob = log_prob[:size, None]
                with _fixed(self.critic):
                    worth = self._worth(self.critic.of(obs, actions[:size], False))
                    self._step(self.actor.optimizer, (temperature * log_prob - worth).mean() + jumps(mean[:size], mean[size:], self.NORMALISED_JUMPS))
                self.actor.net.normalise()
                self._step(self.ent_coef_optimizer, -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean())
            both = torch.cat([obs, later])
            with torch.no_grad():
                _, next_actions, next_log_prob = self._try(later)
                actions = torch.cat([batch.actions, next_actions])
                value = self._aim(self._later(self.critic_target.of(both, actions, True), size)) - temperature * next_log_prob[:, None]
                target = batch.rewards + (1 - batch.dones) * (self.gamma if batch.discounts is None else batch.discounts) * value
            self.critic.optimizer.zero_grad()
            self._pull(self._now(self.critic.of(both, actions, True), size), target)
            self.critic.optimizer.step()
            self.critic.net.normalise()
            with torch.no_grad():
                torch._foreach_lerp_(follow, lead, self.tau)
            self._n_updates += 1

    _now = staticmethod(lambda values, size: values[:size])
    _later = staticmethod(lambda values, size: values[size:])

    def _try(self, obs: torch.Tensor, learns: bool = False) -> tuple[torch.Tensor, ...]:
        """The driver's answer before chance and before tanh, an action drawn around it, and how likely that one was."""
        mean, log_std, more = self.actor.get_action_dist_params(obs, learns) if learns else self.actor.get_action_dist_params(obs)
        return mean, *self.actor.action_dist.log_prob_from_params(mean, log_std, **more)

    @staticmethod
    def _step(optimiser, loss: torch.Tensor) -> None:
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


class QuickSAC(_Quick, SAC):
    _now = staticmethod(lambda values, size: tuple(value[:size] for value in values))
    _later = staticmethod(lambda values, size: tuple(value[size:] for value in values))

    def _aim(self, values) -> torch.Tensor:
        return torch.minimum(*values) if len(values) == 2 else torch.cat(values, dim=1).amin(1, keepdim=True)

    def _pull(self, values, target: torch.Tensor) -> None:
        (0.5 * sum(F.mse_loss(value, target) for value in values)).backward()

    _worth = _aim


class QuickTQC(_Quick, TQC):
    def _aim(self, quantiles: torch.Tensor) -> torch.Tensor:
        kept = self.critic.quantiles_total - self.top_quantiles_to_drop_per_net * self.critic.n_critics
        return quantiles.flatten(1).sort()[0][:, :kept]

    def _pull(self, quantiles: torch.Tensor, target: torch.Tensor) -> None:
        quantiles.backward(quantile_pull(quantiles.detach(), target))

    def _worth(self, quantiles: torch.Tensor) -> torch.Tensor:
        return quantiles.mean(dim=(1, 2)).unsqueeze(1)


def quantile_pull(quantiles: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The gradient of TQC's loss (quantile_huber_loss of sb3_contrib, not summed over the quantiles) for its quantiles (B, critics, n).

    `target` (B, m) must rise along each row. A target pulls with its distance, at most 1, and weighs p from above and 1 - p from below.
    Sums over the targets in between come from running sums, so not every pair has to be looked at."""
    (batch, critics, n), m = quantiles.shape, target.shape[1]
    middle = target.mean(1, keepdim=True)          # small numbers keep the running sums exact
    at, target = (quantiles.flatten(1) - middle).contiguous(), (target - middle).contiguous()
    sums = F.pad(target.cumsum(1), (1, 0))
    low, here, high = (torch.searchsorted(target, at + by) for by in (-1.0, 0.0, 1.0))
    sum_low, sum_here, sum_high = (sums.gather(1, k) for k in (low, here, high))
    above = sum_high - sum_here - (high - here) * at + (m - high)
    below = sum_here - sum_low - (here - low) * at - low
    share = ((torch.arange(n, device=at.device, dtype=at.dtype) + 0.5) / n).repeat(critics)
    return (-(share * above + (1 - share) * below) / (batch * critics * n * m)).view_as(quantiles)
