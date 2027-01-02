"""FlashSAC's normalised networks (parallel.py) as driver and critics of SAC and TQC.

With plain networks both stood still while 50 to 60% of the cars left the road within a minute. Tests of 8 million steps, one seed each:
SAC lost 0.68 cars per car and minute with them and 0.33 on these.
"""
from __future__ import annotations

import torch
from sb3_contrib.tqc.policies import Critic as QuantileCritic
from sb3_contrib.tqc.policies import TQCPolicy
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy
from torch import Tensor

from .parallel import _FlashNet

LOG_STD = (-5.0, 2.0)
ACTOR, CRITIC = 128, 256        # units between the blocks, as in FlashSAC


class _Halved:
    half = False        # matrix products in 16-bit floats, only inside a learning step (quick_sac.py)

    def _run(self, x: Tensor, learns: bool) -> Tensor:
        with torch.autocast(x.device.type, torch.bfloat16, enabled=self.half, cache_enabled=False):
            return self.net(x[None], learns).float()


class NormalisedActor(_Halved, Actor):
    def __init__(self, *args, least_spread: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        del self.latent_pi, self.mu, self.log_std
        self.net = _FlashNet(1, self.features_dim, ACTOR, 2 * self.action_space.shape[0], least_spread=least_spread)

    def get_action_dist_params(self, obs: Tensor, learns: bool = False) -> tuple[Tensor, Tensor, dict]:
        mean, raw = self._run(obs, learns)[0].chunk(2, dim=-1)
        low, high = LOG_STD
        return mean, low + (high - low) * 0.5 * (1 + torch.tanh(raw)), {}


class _Critics(_Halved):
    def _replace(self, outputs: int, least_spread: float) -> None:
        for k in range(self.n_critics):
            delattr(self, f"qf{k}")
        self.q_networks = []
        size = self.observation_space.shape[0] + self.action_space.shape[0]
        self.net = _FlashNet(self.n_critics, size, CRITIC, outputs, least_spread=least_spread)

    def of(self, obs: Tensor, action: Tensor, learns: bool) -> Tensor:
        """(samples, critics, outputs)"""
        return self._run(torch.cat([obs, action], dim=-1), learns).transpose(0, 1)


class NormalisedCritic(_Critics, ContinuousCritic):
    def __init__(self, *args, least_spread: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._replace(1, least_spread)

    def of(self, obs: Tensor, action: Tensor, learns: bool) -> tuple[Tensor, ...]:
        return super().of(obs, action, learns).unbind(1)

    def forward(self, obs: Tensor, action: Tensor) -> tuple[Tensor, ...]:
        return self.of(obs, action, False)


class NormalisedQuantileCritic(_Critics, QuantileCritic):
    def __init__(self, *args, least_spread: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._replace(self.n_quantiles, least_spread)

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.of(obs, action, False)


class _Policy:
    kind = NormalisedCritic

    def __init__(self, *args, least_spread: float = 0.0, **kwargs):
        self.least_spread = least_spread
        super().__init__(*args, **{**kwargs, "features_extractor_class": FlattenExtractor, "features_extractor_kwargs": None})

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(), "least_spread": self.least_spread}

    def make_actor(self, features_extractor=None):
        return NormalisedActor(**self._update_features_extractor(self.actor_kwargs, features_extractor), least_spread=self.least_spread).to(self.device)

    def make_critic(self, features_extractor=None):
        return self.kind(**self._update_features_extractor(self.critic_kwargs, features_extractor), least_spread=self.least_spread).to(self.device)


class NormalisedSACPolicy(_Policy, SACPolicy):
    pass


class NormalisedTQCPolicy(_Policy, TQCPolicy):
    kind = NormalisedQuantileCritic
