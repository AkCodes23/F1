"""CrossQ whose hidden weights keep unit length.

Plain CrossQ never learned to lap here: batch normalisation hides growing weights from the loss, so they
grew without limit and over half of the driver's units went dead. Dividing each unit's weights by their
length (as in "Scaling Off-Policy RL with Batch and Weight Normalization", 2025) stops that.

The learning step is that of sb3_contrib, written for speed: one built-in operation for a normalisation, no second
pass over the networks to find them, samples gathered by all processors, and 16-bit matrix products where the
processor has units for them. The finished driver and its exams stay in full precision.
"""
from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import CrossQ
from sb3_contrib.common.torch_layers import BatchRenorm
from torch import Tensor
from torch.nn import functional as F

from .normed import NormalisedActor
from .quick_sac import HeldTries, _fixed, jumps

JUMPS = (0.1, 0.01)     # see quick_sac.py; at five times the price it never learned to drive (8 million steps)
PULL, FREE = 0.1, 3.0   # answers beyond FREE before tanh are pulled back, as in parallel.py: at full lock there is no slope to learn from


def normalised_pairs(net: torch.nn.Module) -> list[tuple[torch.nn.Linear, BatchRenorm]]:
    """Every linear layer with the normalisation that follows it. Output layers have none and stay free."""
    pairs = []
    for stack in net.modules():
        if not isinstance(stack, torch.nn.Sequential):
            continue
        layers = list(stack)
        for k, layer in enumerate(layers):
            after = next((m for m in layers[k + 1:] if isinstance(m, (torch.nn.Linear, BatchRenorm))), None)
            if isinstance(layer, torch.nn.Linear) and isinstance(after, BatchRenorm):
                pairs.append((layer, after))
    return pairs


@torch.no_grad()
def normalise(pairs) -> None:
    """Scale each unit to length 1, and its running statistics with it, so the network computes the same."""
    for linear, norm in pairs:
        length = torch.sqrt((linear.weight**2).sum(dim=1) + linear.bias**2).clamp_min(1e-8)
        linear.weight /= length[:, None]
        linear.bias /= length
        norm.ra_mean /= length
        norm.ra_var /= length**2


def _renorm(norm: BatchRenorm, x: Tensor, learns: bool) -> Tensor:
    """What `norm` computes, in one operation. `learns`: by the numbers of this batch, which it also remembers."""
    if not learns:
        return F.batch_norm(x, norm.ra_mean, norm.ra_var, norm.scale, norm.bias, False, 0.0, norm.eps)
    settled = bool(norm.steps > norm.warmup_steps)
    if settled:                         # from then on by the remembered numbers, as far as the batch is not too far from them
        with torch.no_grad():
            var, mean = torch.var_mean(x, dim=0)
            usual = (norm.ra_var + norm.eps).sqrt()
            r = ((var + norm.eps).sqrt() / usual).clamp(1 / norm.rmax, norm.rmax)
            d = ((mean - norm.ra_mean) / usual).clamp(-norm.dmax, norm.dmax)
            whole = var + norm.eps * r**2       # where eps stands in sb3_contrib's formula
            r, d = r * ((var + norm.eps) / whole).sqrt(), d * (var / whole).sqrt()
    norm.steps += 1
    if not settled:
        return F.batch_norm(x, norm.ra_mean, norm.ra_var, norm.scale, norm.bias, True, norm.momentum, norm.eps)
    return (F.batch_norm(x, norm.ra_mean, norm.ra_var, None, None, True, norm.momentum, norm.eps) * r + d) * norm.scale + norm.bias


def _through(layers: torch.nn.Sequential, x: Tensor, learns: bool, half: bool) -> Tensor:
    for layer in layers:
        if isinstance(layer, BatchRenorm):
            x = _renorm(layer, x, learns)
        elif isinstance(layer, torch.nn.Linear) and half and layer.out_features > 1:
            with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
                x = layer(x)
            x = x.float()
        else:
            x = layer(x)
    return x


class NormalisedCrossQ(HeldTries, CrossQ):
    half = False        # matrix products in 16-bit floats while learning

    def _setup_model(self) -> None:
        super()._setup_model()
        for net in (self.actor, self.critic):
            pairs = normalised_pairs(net)
            normalise(pairs)
            net.optimizer.register_step_post_hook(lambda *_, pairs=pairs: normalise(pairs))

    def _try(self, obs: Tensor, learns: bool) -> tuple[Tensor, Tensor, Tensor]:
        """The driver's answer before chance and before tanh, an action drawn around it, and how likely that one was."""
        actor = self.actor
        x = _through(actor.latent_pi, obs, learns, self.half)
        mean = actor.mu(x)
        return mean, *actor.action_dist.log_prob_from_params(mean, actor.log_std(x).clamp(-20, 2))

    def _values(self, obs: Tensor, action: Tensor, learns: bool) -> Tensor:
        x = torch.cat([obs, action], 1)
        return torch.cat([_through(net, x, learns, self.half) for net in self.critic.q_networks], 1)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        if self.use_sde or self.ent_coef_optimizer is None or self._vec_normalize_env is not None:
            return super().train(gradient_steps, batch_size)
        if isinstance(self.actor, NormalisedActor):
            return self._train_on_flash(gradient_steps, batch_size)
        self.policy.set_training_mode(False)        # the networks are told below when to learn from a batch
        actor_step, critic_step, heat_step = self.actor.optimizer, self.critic.optimizer, self.ent_coef_optimizer
        self._update_learning_rate([actor_step, critic_step, heat_step])
        scaled = self.critic.features_extractor     # the same numbers in driver and critics
        seen = {"ent_coef": [], "critic_loss": [], "actor_loss": [], "ent_coef_loss": []}
        for _ in range(gradient_steps):
            self._n_updates += 1
            batch = self.replay_buffer.sample(batch_size)
            heat = self.log_ent_coef.detach().exp()
            with torch.no_grad():
                obs, later = scaled(batch.observations), scaled(batch.next_observations)
                after, next_action, next_log_prob = self._try(later, False)
            both = self._values(torch.cat([obs, later]), torch.cat([batch.actions, next_action]), True)
            guess, ahead = both[:batch_size], both[batch_size:].detach()
            discounts = self.gamma if batch.discounts is None else batch.discounts
            goal = batch.rewards + (1 - batch.dones) * discounts * (ahead.amin(1, keepdim=True) - heat * next_log_prob[:, None])
            loss = 0.5 * ((guess - goal) ** 2).mean(0).sum()
            critic_step.zero_grad()
            loss.backward()
            critic_step.step()
            seen["ent_coef"].append(heat.item())
            seen["critic_loss"].append(loss.item())
            if self._n_updates % self.policy_delay:
                continue
            mean, action, log_prob = self._try(obs, True)
            heat_loss = -(self.log_ent_coef * (log_prob.detach() + self.target_entropy)).mean()
            heat_step.zero_grad()
            heat_loss.backward()
            heat_step.step()
            self.critic.requires_grad_(False)       # its own slopes are not needed here
            loss = (heat * log_prob - self._values(obs, action, False).amin(1)).mean() + jumps(mean, after, JUMPS) + PULL * (mean.abs() - FREE).clamp(min=0.0).square().mean()
            actor_step.zero_grad()
            loss.backward()
            actor_step.step()
            self.critic.requires_grad_(True)
            seen["actor_loss"].append(loss.item())
            seen["ent_coef_loss"].append(heat_loss.item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        for name, values in seen.items():
            if values:
                self.logger.record(f"train/{name}", np.mean(values))

    def _train_on_flash(self, gradient_steps: int, batch_size: int) -> None:
        """CrossQ on FlashSAC's networks (normed.py): one critic sees now and later in one batch, and there is no slow copy of it.
        On its own networks it levelled off with 40% of the cars off the road a minute, in three seeds."""
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer, self.ent_coef_optimizer])
        self.actor.half = self.critic.half = self.half
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size)
            obs, later, size = batch.observations, batch.next_observations, len(batch.rewards)
            both, heat = torch.cat([obs, later]), self.log_ent_coef.detach().exp()
            if self._n_updates % 2 == 0 and self._n_updates >= self.driver_waits:
                mean, log_std, _ = self.actor.get_action_dist_params(both, True)
                action, log_prob = self.actor.action_dist.log_prob_from_params(mean, log_std)
                log_prob = log_prob[:size]
                with _fixed(self.critic):
                    worth = torch.cat(self.critic.of(obs, action[:size], False), 1).amin(1)
                    self._one_step(self.actor.optimizer, (heat * log_prob - worth).mean() + jumps(mean[:size], mean[size:], JUMPS))
                self.actor.net.normalise()
                self._one_step(self.ent_coef_optimizer, -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean())
            with torch.no_grad():
                mean, log_std, _ = self.actor.get_action_dist_params(later)
                next_action, next_log_prob = self.actor.action_dist.log_prob_from_params(mean, log_std)
            values = torch.cat(self.critic.of(both, torch.cat([batch.actions, next_action]), True), 1)
            ahead = values[size:].detach().amin(1, keepdim=True) - heat * next_log_prob[:, None]
            goal = batch.rewards + (1 - batch.dones) * (self.gamma if batch.discounts is None else batch.discounts) * ahead
            self._one_step(self.critic.optimizer, 0.5 * (values[:size] - goal).square().mean(0).sum())
            self.critic.net.normalise()
            self._n_updates += 1
        self.actor.half = False     # it drives in full precision

    @staticmethod
    def _one_step(optimiser, loss: Tensor) -> None:
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
