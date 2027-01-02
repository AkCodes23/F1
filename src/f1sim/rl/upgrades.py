"""Upgrades to the learners, for after the training round of 2026-12-20. Off unless `--upgraded` is given.

Every algorithm gets the same kinds of change, so the comparison stays even:
- Inputs normalised by their running mean and spread, inside the network, so a saved driver needs nothing else.
  FastTD3 and FlashSAC had this already; PPO, Apprentice, SAC and TQC did not.
- Critics without any normalisation get layer normalisation after every hidden layer: SAC, TQC and FastTD3.
  The critics of FlashSAC and CrossQ are normalised throughout already. (Ball et al. 2023, RLPD; Nauman et al. 2024,
  "Overestimation, Overfitting, and Plasticity in Actor-Critic"; Seo et al. 2025, FastSAC.)
- Off-policy learners use 3-step returns (SAC, TQC, CrossQ, FastTD3, FlashSAC). PPO and the Apprentice already look many
  steps ahead through their advantage estimate (GAE, lambda 0.95).
- On request, an input counts as spread out by at least LEAST_SPREAD (part of `--bundle`).
Without `--upgraded`, every result is bit-identical to before.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.tqc.policies import TQCPolicy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import SACPolicy
from torch import nn

from .normed import NormalisedSACPolicy, NormalisedTQCPolicy

N_STEP = 3          # steps of reward before the critic's own guess takes over
LEAST_SPREAD = 0.1  # inputs are made to be about -1..1; one that never moved must not be blown up when it does (a flag, rain) [E]
INPUT_CLIP = 10.0   # spreads from the mean beyond which an input counts no further
EPSILON = 1e-4


class RunningNorm(BaseFeaturesExtractor):
    """Scales every input by the running mean and variance of all inputs seen so far.

    The buffers are named running_* so that Stable-Baselines3 copies them into target critics with every update.
    """

    def __init__(self, observation_space: gym.spaces.Box, least_spread: float = 0.0):
        size = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=size)
        self.register_buffer("running_mean", torch.zeros(size))
        self.register_buffer("running_var", torch.ones(size))
        self.register_buffer("running_count", torch.tensor(EPSILON))
        self.register_buffer("running_least", torch.tensor(float(least_spread) ** 2))

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        state_dict.setdefault(prefix + "running_least", torch.zeros(()))  # drivers saved before there was one
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        scaled = (obs.flatten(1) - self.running_mean) / torch.sqrt(torch.maximum(self.running_var, self.running_least) + EPSILON)
        return scaled.clamp(-INPUT_CLIP, INPUT_CLIP)

    @torch.no_grad()
    def track(self, obs: torch.Tensor) -> None:
        obs = obs.flatten(1).to(self.running_mean)
        n, total = len(obs), self.running_count + len(obs)
        delta = obs.mean(0) - self.running_mean
        self.running_var.copy_((self.running_var * self.running_count + obs.var(0, correction=0) * n
                                + delta**2 * self.running_count * n / total) / total)
        self.running_mean.add_(delta * n / total)
        self.running_count.copy_(total)


def track_inputs(policy: nn.Module, obs) -> None:
    """Show newly seen observations to every input normaliser of the policy, targets included, so all agree."""
    norms = [m for m in policy.modules() if isinstance(m, RunningNorm)]
    if norms:
        tensor = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=norms[0].running_mean.device)
        for norm in norms:
            norm.track(tensor)


class TrackInputs(BaseCallback):
    """Keeps the input normalisers of a Stable-Baselines3 model up to date with what the cars see."""

    def _on_step(self) -> bool:
        track_inputs(self.model.policy, self.locals["new_obs"])
        return True


def with_layer_norm(net: nn.Sequential) -> nn.Sequential:
    """The same network with layer normalisation after every linear layer but the last."""
    linears = [m for m in net if isinstance(m, nn.Linear)]
    layers = []
    for module in net:
        layers.append(module)
        if isinstance(module, nn.Linear) and module is not linears[-1]:
            layers.append(nn.LayerNorm(module.out_features))
    return nn.Sequential(*layers)


def _normalise_critics(critic: nn.Module) -> nn.Module:
    for i, net in enumerate(critic.q_networks):
        critic.q_networks[i] = with_layer_norm(net)
        critic.add_module(f"qf{i}", critic.q_networks[i])
    return critic.to(next(critic.parameters()).device)


class NormedSACPolicy(SACPolicy):
    """SAC whose critics have layer normalisation. Made before the optimiser, so it learns the new parts too."""

    def make_critic(self, features_extractor=None):
        return _normalise_critics(super().make_critic(features_extractor))


class NormedTQCPolicy(TQCPolicy):
    def make_critic(self, features_extractor=None):
        return _normalise_critics(super().make_critic(features_extractor))


class NormedPPOPolicy(ActorCriticPolicy):
    """PPO whose driver and critic have layer normalisation. Made before the optimiser, as above."""

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        both = self.mlp_extractor
        both.policy_net, both.value_net = with_layer_norm(both.policy_net).to(self.device), with_layer_norm(both.value_net).to(self.device)


POLICIES = {"sac": NormalisedSACPolicy, "tqc": NormalisedTQCPolicy, "crossq": NormalisedSACPolicy}      # the two above are for drivers trained earlier


def stable_baselines_changes(algo: str, gamma: float, least_spread: float = 0.0) -> dict:
    """Arguments for an upgraded Stable-Baselines3 model; the policy class goes in place of "MlpPolicy"."""
    change: dict = {"policy": POLICIES[algo], "policy_kwargs": {"least_spread": least_spread}} if algo in POLICIES else {
        "policy": NormedPPOPolicy if algo == "ppo" else "MlpPolicy", "policy_kwargs": {"features_extractor_class": RunningNorm, "features_extractor_kwargs": {"least_spread": least_spread}}}
    if algo in (*POLICIES, "crossq"):
        from .quick_sac import QuickMemory
        change |= {"replay_buffer_class": QuickMemory, "replay_buffer_kwargs": {"n_steps": N_STEP, "gamma": gamma}}
    return change


def parallel_changes(algo: str, least_spread: float = 0.0) -> dict:
    """Changes to the Settings of FastTD3 and FlashSAC."""
    # FastTD3 with plain networks stayed between 30 and 50% of cars off a minute. Batch and target speed go with the networks.
    own = {"normalised": True, "batch": 1024, "tau": 0.01} if algo == "fasttd3" else {}
    return {"n_step": N_STEP, "least_spread": least_spread, **own}
