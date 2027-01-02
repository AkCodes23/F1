"""Off-policy learners built for thousands of cheap simulated cars and one GPU.

FlashSAC  (Kim et al. 2026, arXiv 2604.04539): soft actor-critic with few, large updates. Weights,
          features and returns are kept normalised so the critic stays stable. The networks and losses
          follow the authors' MIT-licensed code (github.com/Holiday-Robot/FlashSAC, (c) 2026 Holiday
          Robotics), without compilation or 16-bit floats.
FastTD3   (Seo et al. 2025, arXiv 2505.22642): deterministic policy, distributional twin critics, very
          large batches and a different noise level for each car. Written from the paper.

Both offer predict/save/load like a Stable-Baselines3 model, so evaluation and the viewer do not care.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .recorded import Recorded, ready, set_rate
from .replay import Replay

ATOMS = 101
REFILL_STEPS = 100   # a loaded critic would fit itself to the first few samples of an almost empty memory [E]
# At the start of a stage those 5 s are all beginnings of runs, and the situations and rewards are new to the critic. Drivers of stage 1 went from
# 2 to 69% of cars off a minute within the first 0.4 million steps of stage 2, and learned again without what they had known about passing.
# So the memory is filled nearly to the brim first, and then the critic learns alone for a while.
STAGE_STEPS, CRITIC_FIRST = 700, 3000    # steps of every car; updates


@dataclass(frozen=True)
class Settings:
    cars: int = 1024
    batch: int = 2048
    updates_per_step: int = 2
    policy_delay: int = 2
    warmup_steps: int = 10       # simulation steps of every car before learning starts
    buffer_steps: int = 1000     # per car
    gamma: float = 0.99
    tau: float = 0.01
    rate: float = 3e-4
    final_rate_share: float = 0.5
    value_range: tuple[float, float] = (-5.0, 5.0)
    switches: int = 0           # the last so many actions are switches, which need wider tries to change anything
    n_step: int = 1              # steps of reward in a learning target; above 1 only with --upgraded
    normalised: bool = False     # FastTD3 with the normalised networks of FlashSAC; only with --upgraded
    least_spread: float = 0.0    # an input counts as spread out at least this much; above 0 only with --bundle
    half: bool = False           # networks in 16-bit floats, on a graphics card
    recorded: bool = False       # updates recorded once and repeated, on a graphics card (recorded.py)

    def __post_init__(self):
        if not 1 <= self.n_step < self.buffer_steps:
            raise ValueError(f"n_step must be from 1 to {self.buffer_steps - 1}")


def project_returns(log_probs: Tensor, reward: Tensor, discount: Tensor, support: Tensor, bonus=0.0) -> Tensor:
    """Distribution of reward + discount * (value + bonus), put back on the fixed support (B, atoms)."""
    low, high, width = support[0], support[-1], support[1] - support[0]
    value = (reward[:, None] + discount[:, None] * (support[None] + bonus)).clamp(low, high)
    place = ((value - low) / width).clamp(0, len(support) - 1)
    below = place.floor().long()
    above = (below + 1).clamp(max=len(support) - 1)
    share, probs = place - below, log_probs.exp()
    out = torch.zeros_like(probs)
    out.scatter_add_(1, below, probs * (1 - share))
    return out.scatter_add_(1, above, probs * share)


def _of_lower_critic(log_probs: Tensor, support: Tensor) -> Tensor:
    """From two critics (2, B, atoms), the distribution with the lower mean for each sample."""
    worst = (log_probs.exp() @ support).argmin(dim=0)
    return log_probs[worst, torch.arange(len(worst), device=worst.device)]


def _without_least_spread(state_dict: dict, prefix: str) -> None:
    """Drivers saved before there was one had none."""
    state_dict.setdefault(prefix + "least_var", torch.zeros(()))


class ParallelAgent:
    """The parts both learners share: acting, replay, the learning-rate schedule and files."""

    defaults = Settings()
    ATOMS = ATOMS
    REPEAT_MAX = 16            # a try is held for 1..16 steps, short holds most often: one step alone changes too little to learn from

    def __init__(self, obs_size: int, action_size: int, device="cpu", settings: Settings | None = None):
        self.obs_size, self.action_size = obs_size, action_size
        self.device, self.settings = torch.device(device), settings or self.defaults
        self.support = torch.linspace(*self.settings.value_range, self.ATOMS, device=self.device)
        self.actor, self.critic = (net.to(self.device) for net in self._networks())
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.updates, self.replay, self.steps = 0, None, 0
        odds = torch.arange(1, self.REPEAT_MAX + 1, dtype=torch.float32) ** -2
        self._repeat_odds, self._hold, self._noise = odds / odds.sum(), 0, None
        self._parts: dict[str, Recorded] = {}
        self.driver_waits = 0    # updates until which only the critic learns
        self.refill = 0          # steps of every car to gather before learning goes on, for a learner that was loaded

    rate_share = None   # the learning rate over the time, where it is not the usual one (algorithms.py, later_share)
    _whole = False      # while it answers as the finished driver

    def _halved(self):
        """Runs what is inside in 16-bit floats where that is quicker and safe (matrix products), if the settings say so."""
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.settings.half and not self._whole, cache_enabled=False)

    def _held_noise(self, like: Tensor) -> Tensor:
        if self._hold == 0:
            self._noise = torch.randn_like(like)
            self._hold = int(torch.multinomial(self._repeat_odds, 1)) + 1
        self._hold -= 1
        return self._noise

    def _fused(self) -> dict:
        """One operation for all weights together, on a graphics card."""
        return {"fused": True} if self.device.type == "cuda" else {}

    def make_replay(self) -> Replay:
        s = self.settings
        return Replay(s.buffer_steps, s.cars, self.obs_size, self.action_size, self.device, s.gamma, s.n_step)

    def observe(self, obs, action, reward, next_obs, terminated, truncated) -> None:
        if self.replay is None:
            self.replay = self.make_replay()
        tensors = [torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)
                   for a in (obs, action, reward, next_obs, terminated, truncated)]
        self._track_statistics(tensors[0], tensors[2], torch.maximum(tensors[4], tensors[5]))
        self.replay.add(*tensors)

    def learn(self, progress: float) -> None:
        """The updates that go with one simulation step. `progress` runs from 0 to 1 over the budget."""
        s = self.settings
        if self.replay is None or self.replay.filled < max(s.warmup_steps, self.refill):
            return
        share = self.rate_share(progress) if self.rate_share else s.final_rate_share + (1 - s.final_rate_share) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        if self._recording and not self._parts:
            for optimiser in self.optimisers:
                ready(optimiser, self.device)
        for optimiser in self.optimisers:
            set_rate(optimiser, s.rate * share)
        for _ in range(s.updates_per_step):
            self._update(self.replay.sample(s.batch), update_policy=self.updates % s.policy_delay == 0 and self.updates >= self.driver_waits)
            self.updates += 1

    @property
    def _recording(self) -> bool:
        return self.settings.recorded and self.device.type == "cuda"

    def _do(self, part, *given: Tensor) -> None:
        """One part of an update, a method that only works on what it is given and on the networks."""
        if part.__name__ not in self._parts:
            self._parts[part.__name__] = Recorded(part, self._recording)
        self._parts[part.__name__](*given)

    def _follow(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), self.settings.tau)

    def predict(self, obs, deterministic: bool = True):
        self._whole = True      # the driver that is saved has no 16-bit floats either
        try:
            action = self._answer(obs)
        finally:
            self._whole = False
        return action, None

    @torch.no_grad()
    def _answer(self, obs) -> np.ndarray:
        return self._mean_action(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).cpu().numpy()

    def save(self, path) -> None:
        path = Path(path)
        path = path if path.suffix == ".zip" else path.with_name(path.name + ".zip")
        partial = path.with_suffix(".partial")  # renamed when complete, so a viewer never reads half a file
        torch.save({"actor": self.actor.state_dict(), "sizes": (self.obs_size, self.action_size)}, partial)
        partial.replace(path)

    def learner_state(self) -> dict:
        """Everything that learning goes on from, except the replay memory, which is hundreds of megabytes and fills again."""
        return {"nets": {name: getattr(self, name).state_dict() for name in ("actor", "critic", "target")},
                "optimisers": [optimiser.state_dict() for optimiser in self.optimisers],
                "updates": self.updates, "steps": self.steps, "own": self._own_state(), "driver_waits": self.driver_waits}

    def load_learner_state(self, state: dict) -> None:
        for name, weights in state["nets"].items():
            getattr(self, name).load_state_dict(weights)
        for optimiser, kept in zip(self.optimisers, state["optimisers"], strict=True):
            optimiser.load_state_dict(kept)
        self._parts = {}         # a recording would go on with the old memory of the optimisers
        self.updates, self.steps, self.refill = state["updates"], state["steps"], REFILL_STEPS
        self.driver_waits = state.get("driver_waits", 0)
        self._load_own_state(state["own"])

    def _own_state(self) -> dict:
        """What only one of the two learners has."""
        return {}

    def _load_own_state(self, state: dict) -> None:
        pass

    @classmethod
    def load(cls, path, device="cpu"):
        saved = torch.load(path, map_location=device, weights_only=True)
        agent = cls(*saved["sizes"], device=device)
        agent.actor.load_state_dict(saved["actor"])
        return agent

    def _step(self, optimiser, loss: Tensor) -> None:
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()

    def _track_statistics(self, obs, reward, done) -> None:
        pass

    def expected(self, obs: Tensor, action: Tensor) -> Tensor:
        """What the lower of the two critics expects, for health.py."""
        raise NotImplementedError

    def spread(self, obs: Tensor) -> float:
        """Mean spread of the actions while exploring."""
        raise NotImplementedError


# ---------------------------------------------------------------- FlashSAC

class _UnitLinear(nn.Module):
    """`heads` independent linear maps whose rows stay unit vectors."""

    def __init__(self, heads: int, inputs: int, outputs: int):
        super().__init__()
        self.weight = nn.Parameter(torch.stack([nn.init.orthogonal_(torch.empty(outputs, inputs)) for _ in range(heads)]))

    def forward(self, x: Tensor) -> Tensor:  # (heads, batch, inputs)
        return torch.bmm(x, self.weight.transpose(1, 2)).float()  # what follows is normalised, which 16 bits are too few for

    def of_head(self, x: Tensor, head: int) -> Tensor:  # (batch, inputs)
        return F.linear(x, self.weight[head]).float()

    def normalise(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class _Norm(nn.Module):
    """Batch normalisation per head, with scale and shift kept at a fixed joint length."""

    def __init__(self, heads: int, size: int, momentum: float = 0.01, least_spread: float = 0.0):
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(heads, 1, size)), nn.Parameter(torch.zeros(heads, 1, size))
        self.register_buffer("mean", torch.zeros(heads, 1, size))
        self.register_buffer("var", torch.ones(heads, 1, size))
        self.register_buffer("least_var", torch.tensor(float(least_spread) ** 2))
        self.momentum = momentum

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        _without_least_spread(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor, training: bool) -> Tensor:
        mean, var = self.mean, self.var
        if training:
            if x.device.type == "cpu":      # var_mean takes several times as long there
                mean = x.mean(1, keepdim=True)
                var = (x - mean).square().mean(1, keepdim=True)
            else:
                var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
            with torch.no_grad():
                self.mean.lerp_(mean, self.momentum)
                self.var.lerp_(var * x.shape[1] / (x.shape[1] - 1), self.momentum)
        return (x - mean) * torch.rsqrt(torch.maximum(var, self.least_var) + 1e-5) * self.scale + self.shift

    def of_head(self, x: Tensor, head: int, training: bool) -> Tensor:
        """The same for one head (batch, size) and no least spread, as one operation: on a processor six times as fast."""
        return F.batch_norm(x, self.mean[head, 0], self.var[head, 0], self.scale[head, 0], self.shift[head, 0],
                            training, self.momentum, 1e-5)

    def normalise(self) -> None:
        size = torch.sqrt((self.scale**2 + self.shift**2).sum(-1, keepdim=True) / self.scale.shape[-1] + 1e-8)
        self.scale.div_(size)
        self.shift.div_(size)


class _FlashNet(nn.Module):
    """Normalised input, residual blocks, RMS norm, linear output. One copy per head."""

    def __init__(self, heads: int, inputs: int, hidden: int, outputs: int, blocks: int = 2, expansion: int = 4,
                 least_spread: float = 0.0):
        super().__init__()
        self.heads = heads
        self.input_norm, self.embed = _Norm(heads, inputs, least_spread=least_spread), _UnitLinear(heads, inputs, hidden)
        self.blocks = nn.ModuleList(nn.ModuleList([
            _UnitLinear(heads, hidden, hidden * expansion), _Norm(heads, hidden * expansion),
            _UnitLinear(heads, hidden * expansion, hidden), _Norm(heads, hidden)]) for _ in range(blocks))
        self.rms_scale = nn.Parameter(torch.ones(heads, 1, hidden))
        self.out, self.bias = _UnitLinear(heads, hidden, outputs), nn.Parameter(torch.zeros(heads, 1, outputs))
        self.normalise()

    def forward(self, x: Tensor, training: bool) -> Tensor:
        x = self.embed(self.input_norm(x.expand(self.heads, -1, -1), training))
        if x.device.type == "cpu":
            x = torch.stack([self._head_blocks(x[head], head, training) for head in range(self.heads)])
            return self.out(x) + self.bias
        for widen, norm1, narrow, norm2 in self.blocks:
            x = x + F.relu(norm2(narrow(F.relu(norm1(widen(x), training))), training))
        x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.rms_scale
        return self.out(x) + self.bias

    def _head_blocks(self, x: Tensor, head: int, training: bool) -> Tensor:
        """The blocks and the RMS norm of one head. One after the other, a head's numbers stay close to the processor."""
        for widen, norm1, narrow, norm2 in self.blocks:
            y = F.relu(norm1.of_head(widen.of_head(x, head), head, training), inplace=True)
            x = x + F.relu(norm2.of_head(narrow.of_head(y, head), head, training), inplace=True)
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.rms_scale[head]

    @torch.no_grad()
    def normalise(self) -> None:
        for module in self.modules():
            if isinstance(module, (_UnitLinear, _Norm)):
                module.normalise()
        self.rms_scale.mul_(torch.rsqrt((self.rms_scale**2).mean(-1, keepdim=True) + 1e-8))


class FlashSAC(ParallelAgent):
    # Half the authors' batch: a processor needs two thirds of the time for it, and in the same time a driver got further (short runs).
    defaults = replace(Settings(), batch=1024)
    LOG_STD = (-10.0, 2.0)
    TARGET_STD = 0.15          # exploration the temperature aims for, per action
    SWITCH_STD = 0.235         # ...and for each switch: 14% of its tries leave the middle, as with FastTD3 (algorithms.py)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.01), device=self.device))
        self.optimisers = [torch.optim.Adam(p, lr=self.settings.rate, **self._fused())
                           for p in (self.actor.parameters(), self.critic.parameters(), [self.log_temperature])]
        stds = [self.TARGET_STD] * (self.action_size - self.settings.switches) + [self.SWITCH_STD] * self.settings.switches
        self.target_entropy = sum(0.5 * math.log(2 * math.pi * math.e * std**2) for std in stds)
        self._return = torch.zeros(1, device=self.device)
        self._count, self._mean, self._var = 0.0, 0.0, 1.0

    def _networks(self):
        least = self.settings.least_spread
        return (_FlashNet(1, self.obs_size, 128, 2 * self.action_size, least_spread=least),
                _FlashNet(2, self.obs_size + self.action_size, 256, ATOMS, least_spread=least))

    def _own_state(self) -> dict:
        return {"log_temperature": self.log_temperature.detach(), "count": self._count,
                "mean": self._mean, "var": self._var}

    def _load_own_state(self, state: dict) -> None:
        with torch.no_grad():
            self.log_temperature.copy_(state["log_temperature"])
        self._count, self._mean, self._var = (state[name] for name in ("count", "mean", "var"))

    def _policy(self, obs: Tensor, training: bool) -> tuple[Tensor, Tensor]:
        with self._halved():
            mean, raw = self.actor(obs[None], training)[0].chunk(2, dim=-1)
        low, high = self.LOG_STD
        return mean, torch.exp(low + (high - low) * 0.5 * (1 + torch.tanh(raw)))

    def _sample(self, obs: Tensor, training: bool) -> tuple[Tensor, Tensor]:
        mean, std = self._policy(obs, training)
        policy = torch.distributions.Normal(mean, std)
        raw = policy.rsample()
        squash = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        return torch.tanh(raw), (policy.log_prob(raw) - squash).sum(-1)

    def _mean_action(self, obs: Tensor) -> Tensor:
        return torch.tanh(self._policy(obs, False)[0])

    def expected(self, obs: Tensor, action: Tensor) -> Tensor:
        return (self.critic(torch.cat([obs, action], -1)[None], False).float().softmax(-1) @ self.support).amin(0)

    def spread(self, obs: Tensor) -> float:
        return float(self._policy(obs, False)[1].mean())

    @torch.no_grad()
    def explore(self, obs) -> np.ndarray:
        mean, std = self._policy(torch.as_tensor(obs, dtype=torch.float32, device=self.device), False)
        return torch.tanh(mean + std * self._held_noise(mean)).cpu().numpy()

    def _track_statistics(self, obs, reward, done) -> None:
        """Spread of the discounted return, used to scale rewards."""
        self._return = self.settings.gamma * (1 - done) * self._return + reward
        n, mean, var = len(reward), self._return.mean(), self._return.var(correction=0)
        total, delta = self._count + n, mean - self._mean
        self._var = (self._var * self._count + var * n + delta**2 * self._count * n / total) / total
        self._mean, self._count = self._mean + delta * n / total, total

    def _scale(self) -> Tensor:
        """Returns are divided by this, so that they fit the critic's range. The authors leave room for the largest return ever seen: here one pile-up of 28
        made the usual ones (4 on average) so small that a place won was less than one step of that range, and the driver was slow and never attacked."""
        spread = torch.sqrt(torch.as_tensor(self._var, device=self.device) + 1e-8)
        return torch.maximum(spread, (abs(self._mean) + 3 * spread) / self.settings.value_range[1])

    def _update(self, batch, update_policy: bool) -> None:
        obs, action, reward, next_obs, discount = batch
        reward = reward / self._scale()
        if update_policy:
            self._do(self._teach_actor, obs, next_obs)
        self._do(self._teach_critic, obs, action, reward, next_obs, discount)

    def _teach_actor(self, obs, next_obs) -> None:
        actor_step, _, temperature_step = self.optimisers
        both, log_prob = self._sample(torch.cat([obs, next_obs]), True)
        chosen, log_prob = both[: len(obs)], log_prob[: len(obs)]
        self.critic.requires_grad_(False)
        with self._halved():
            guess = self.critic(torch.cat([obs, chosen], -1)[None], False)
        value = (guess.softmax(-1) @ self.support).amin(0)
        self._step(actor_step, (self.log_temperature.exp().detach() * log_prob - value).mean())
        self.critic.requires_grad_(True)
        self.actor.normalise()
        self._step(temperature_step, self.log_temperature.exp() * (-log_prob.detach().mean() - self.target_entropy))

    def _teach_critic(self, obs, action, reward, next_obs, discount) -> None:
        with torch.no_grad():
            next_action, next_log_prob = self._sample(next_obs, False)
            pairs = torch.cat([torch.cat([obs, next_obs]), torch.cat([action, next_action])], -1)[None]
            with self._halved():
                ahead = self.target(pairs, True)
            ahead = ahead[:, len(obs):].log_softmax(-1)
            bonus = -(self.log_temperature.exp() * next_log_prob)[:, None]
            goal = project_returns(_of_lower_critic(ahead, self.support), reward, discount, self.support, bonus)
        with self._halved():
            guess = self.critic(pairs, True)
        guess = guess[:, : len(obs)].log_softmax(-1)
        self._step(self.optimisers[1], -(goal * guess).sum(-1).mean())
        self.critic.normalise()
        self._follow()


# ---------------------------------------------------------------- FastTD3

def _mlp(inputs: int, sizes: tuple[int, ...], outputs: int) -> nn.Sequential:
    layers = []
    for a, b in zip((inputs, *sizes), sizes):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-1], outputs))


class _Actor(nn.Module):
    """Policy together with the running normalisation of its inputs."""

    def __init__(self, inputs: int, outputs: int, least_spread: float = 0.0):
        super().__init__()
        self.net = _mlp(inputs, (512, 256, 128), outputs)
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("var", torch.ones(inputs))
        self.register_buffer("count", torch.tensor(1e-4))
        self.register_buffer("least_var", torch.tensor(float(least_spread) ** 2))

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:
        _without_least_spread(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def scaled(self, obs: Tensor) -> Tensor:
        return (obs - self.mean) / torch.sqrt(torch.maximum(self.var, self.least_var) + 1e-4)

    def forward(self, obs: Tensor) -> Tensor:
        return torch.tanh(self.net(self.scaled(obs)))

    @torch.no_grad()
    def track(self, obs: Tensor) -> None:
        n, total = len(obs), self.count + len(obs)
        delta = obs.mean(0) - self.mean
        self.var.copy_((self.var * self.count + obs.var(0, correction=0) * n + delta**2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)


class FastTD3(ParallelAgent):
    # The paper's batch is 32,768. On a processor 4096 taught more than 8192 in the same time (3 seeds). Returns here are at most about 8.
    defaults = replace(Settings(), batch=4096, tau=0.1, final_rate_share=1.0, value_range=(-10.0, 10.0))
    ATOMS = 251                # 0.08 apart: a step earns about 0.04, and 0.2 apart such small differences were hard to learn
    NOISE = (0.001, 0.4)
    TARGET_NOISE, TARGET_CLIP = 0.2, 0.5
    AROUND = 0.2               # the driver asks the critic about actions around its own: at a single point it learns the critic's mistakes
    # A driver without random actions is free to swing the steering fully left and right at every step where the critic sees little difference.
    # So it pays for the change from one step to the next: steering, pedals, and the switches nothing (Mysore et al. 2021, arXiv 2012.06644).
    JUMPS = (0.5, 0.05)
    FREE, PULL = 3.0, 0.1      # before tanh, an output may grow to FREE (99.5% of full travel); beyond it, it is pulled back

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        decay = 0.0 if self.settings.normalised else 0.1      # normalised weights keep their length by themselves
        self.optimisers = [torch.optim.AdamW(net.parameters(), lr=self.settings.rate, weight_decay=decay, **self._fused())
                           for net in (self.actor, self.critic)]
        self._std = None

    def _networks(self):
        least, pairs = self.settings.least_spread, self.obs_size + self.action_size
        if self.settings.normalised:
            return (_FlashNet(1, self.obs_size, 128, self.action_size, least_spread=least),
                    _FlashNet(2, pairs, 256, self.ATOMS, least_spread=least))
        return (_Actor(self.obs_size, self.action_size, least),
                nn.ModuleList(_mlp(pairs, (1024, 512, 256), self.ATOMS) for _ in range(2)))

    @classmethod
    def load(cls, path, device="cpu"):
        saved = torch.load(path, map_location=device, weights_only=True)
        agent = cls(*saved["sizes"], device=device, settings=replace(cls.defaults, normalised="net.0.weight" not in saved["actor"]))
        agent.actor.load_state_dict(saved["actor"])
        return agent

    def _raw_action(self, obs: Tensor, training: bool = False) -> Tensor:
        with self._halved():
            raw = self.actor(obs[None], training)[0] if self.settings.normalised else self.actor.net(self.actor.scaled(obs))
        return raw.float()

    def _mean_action(self, obs: Tensor) -> Tensor:
        return torch.tanh(self._raw_action(obs))

    def expected(self, obs: Tensor, action: Tensor) -> Tensor:
        return (self._values(self.critic, obs, action).exp() @ self.support).amin(0)

    def spread(self, obs: Tensor) -> float:
        return float("nan") if self._std is None else float(self._std.mean())

    @torch.no_grad()
    def explore(self, obs) -> np.ndarray:
        action = self._mean_action(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if self._std is None:
            self._std = torch.empty(len(action), 1, device=self.device).uniform_(*self.NOISE)
        return (action + self._std * self._held_noise(action)).clamp(-1, 1).cpu().numpy()

    def _track_statistics(self, obs, reward, done) -> None:
        if not self.settings.normalised:
            self.actor.track(obs)
        if self._std is not None:  # a car gets a new noise level with each episode
            fresh = torch.empty_like(self._std).uniform_(*self.NOISE)
            self._std = torch.where(done[:, None] > 0, fresh, self._std)

    def _values(self, critics, obs: Tensor, action: Tensor, training: bool = False) -> Tensor:
        pairs = torch.cat([obs if self.settings.normalised else self.actor.scaled(obs), action], -1)
        with self._halved():
            guesses = critics(pairs[None], training) if self.settings.normalised else torch.stack([critic(pairs) for critic in critics])
        return guesses.float().log_softmax(-1)

    def _update(self, batch, update_policy: bool) -> None:
        self._do(self._teach_critic, *batch)
        if update_policy:
            self._do(self._teach_actor, batch[0], batch[3])
        self._do(self._follow)

    def _teach_critic(self, obs, action, reward, next_obs, discount) -> None:
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.TARGET_NOISE).clamp(-self.TARGET_CLIP, self.TARGET_CLIP)
            later = (self._mean_action(next_obs) + noise).clamp(-1, 1)
            now, then = (obs, action), (next_obs, later)
            if self.settings.normalised:        # its critics see this sight and the next one together, so that both are scaled alike
                now = then = torch.cat([obs, next_obs]), torch.cat([action, later])
            ahead = self._values(self.target, *then, True)[:, -len(obs):]
            # Both critics together: the lower one of the two expected only half of what the driver earned.
            goal = project_returns(ahead.exp().mean(0).log(), reward, discount, self.support)
        guess = self._values(self.critic, *now, True)[:, : len(obs)]
        self._step(self.optimisers[1], -(goal * guess).sum(-1).sum(0).mean())
        if self.settings.normalised:
            self.critic.normalise()

    def _teach_actor(self, obs, next_obs) -> None:
        self.critic.requires_grad_(False)
        raw = self._raw_action(torch.cat([obs, next_obs]), True)
        action, later = torch.tanh(raw).chunk(2)
        near = (action + self.AROUND * torch.randn_like(action)).clamp(-1, 1)
        value = (self._values(self.critic, obs, near).exp() @ self.support).amin(0)
        price = action.new_tensor(self.JUMPS)
        jumps = ((action - later)[:, :len(price)].square() @ price).mean()
        # Far out, tanh is flat and the critic can no longer move the action: a driver whose first guess is full lock would keep it.
        beyond = (raw.abs() - self.FREE).clamp(min=0.0)
        self._step(self.optimisers[0], self.PULL * beyond.square().mean() + jumps - value.mean())
        self.critic.requires_grad_(True)
        if self.settings.normalised:
            self.actor.normalise()


AGENTS = {"flashsac": FlashSAC, "fasttd3": FastTD3}


def train(agent: ParallelAgent, env, keep_going) -> None:
    """Drive and learn until `keep_going(agent, steps)` says stop; it also reports progress 0..1."""
    obs = env.reset()
    while keep_going(agent, agent.steps):
        action = agent.explore(obs)
        env.step_async(action)
        agent.learn(keep_going.progress)  # while the circuits drive; it misses only the step in flight
        fresh, reward, done, infos = env.step_wait()
        next_obs, truncated = fresh.copy(), np.zeros(len(done), dtype=np.float32)
        for c in np.flatnonzero(done):
            next_obs[c], truncated[c] = infos[c]["terminal_observation"], infos[c]["TimeLimit.truncated"]
        agent.observe(obs, action, reward, next_obs, done * (1 - truncated), truncated)
        obs, agent.steps = fresh, agent.steps + len(done)
