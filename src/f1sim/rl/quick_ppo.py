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
from stable_baselines3.common.distributions import DiagGaussianDistribution

from .recorded import Recorded, ready, set_rate

EASING, LEAST_EASE = 1.3, 0.01
PAIRS = 4096    # sights with the one that follows, in every batch


class LinkedTries(DiagGaussianDistribution):
    """Tries that hang together over time: each is LINK of the one before and the rest new, and by itself as wide as before.

    One step is a twentieth of a second. A try that lasts no longer hardly moves the car, so noise hid what it was worth: a driver that had stood
    still at 43% of cars off a minute came to 22% within 6 million steps with this (one seed), and to 31% with tries of the usual kind."""

    LINK = 0.85

    def __init__(self, action_dim: int):
        super().__init__(action_dim)
        self._last = None

    def sample(self) -> torch.Tensor:
        mean, spread = self.distribution.mean, self.distribution.stddev
        fresh = torch.randn_like(mean)
        if self._last is not None and self._last.shape == fresh.shape:
            fresh = self.LINK * self._last + (1 - self.LINK**2) ** 0.5 * fresh
        self._last = fresh
        return mean + spread * fresh


class QuickPPO(PPO):
    recorded = False    # set by algorithms.py, on a graphics card
    half = False        # set by algorithms.py, on a processor with matrix units
    apart = False           # gradients of driver and critic are cut to their limit one by one; set by algorithms.py
    calm = 0.0              # price on answers that jump from one step to the next, see `_jumps`. Set by algorithms.py
    driver_waits = 0        # steps until which only the critic learns, at the start of a stage (resume.py)
    thorough = False        # the critic learns from a whole round even where the driver has gone far enough, see `train`. Set by algorithms.py
    ease = 1.0              # share of each step of the optimiser that the driver takes, see `_settle`
    least_log_std = None    # of steering and pedals; narrower tries than this show nothing any more. Set by algorithms.py

    def __init__(self, *args, **kwargs):
        self._pairs = None
        self._parts, self.gradient = None, None     # the second: length of the last gradient, for health.py
        with warnings.catch_warnings():     # "primarily intended to run on the CPU": true of the original, see above
            warnings.filterwarnings("ignore", message="You are trying to run")
            super().__init__(*args, **kwargs)

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_parts", "_pairs", "gradient"]

    def set_parameters(self, *args, **kwargs) -> None:
        super().set_parameters(*args, **kwargs)
        self._parts = None      # a recording would go on with the old memory of the optimiser

    def _update_learning_rate(self, optimizers) -> None:
        rate = self.lr_schedule(self._current_progress_remaining)
        for optimiser in optimizers if isinstance(optimizers, list) else [optimizers]:
            set_rate(optimiser, rate)

    @property
    def waiting(self) -> bool:
        return self.num_timesteps < self.driver_waits

    def hold_driver(self, still: bool) -> None:
        """Only the critic learns from now on, or both do."""
        for name, weights in self.policy.named_parameters():
            if "value" not in name:
                weights.requires_grad_(not still)
        self._parts = None      # a recording goes with the weights that learned when it was made

    def train(self) -> None:
        if self.driver_waits:
            self.hold_driver(self.waiting)
            self.driver_waits *= self.waiting
        self.policy.set_training_mode(True)
        steps, on = self._ready()
        self._update_learning_rate(self.policy.optimizer)
        clip = torch.as_tensor(self.clip_range(self._current_progress_remaining), dtype=torch.float32, device=self.device)
        experience = self._experience()
        far = False         # the driver has moved as far as one round may take it
        for epoch in range(self.n_epochs):
            order = torch.as_tensor(np.random.permutation(len(experience[0])), device=self.device)  # the draw of the original
            for picked in order.split(self.batch_size):
                size = len(picked)
                if size not in steps:   # the gradients of a recording lie in its own memory, so each has its own second half
                    steps[size] = Recorded(self._judge, on), Recorded(self._improve, on)
                judge, improve = steps[size]
                moved = judge(clip, *(column[picked] for column in experience), *self._neighbours(), *self._lesson())
                if not far and self.target_kl is not None and moved.item() > 1.5 * self.target_kl:
                    self._n_updates += 1
                    if not self.thorough:
                        return
                    far = True
                    self._settle((epoch + 1) / self.n_epochs)
                    self.hold_driver(True)
                    steps, on = self._ready()
                    continue
                improve()
            self._n_updates += not far
        if far:
            self.hold_driver(False)
        elif self.thorough and not self.waiting and not getattr(self, "settling", False):     # one that stands still says nothing about its steps
            self._settle(None)

    def _ready(self) -> tuple[dict, bool]:
        if self._parts is None:
            on = self.recorded and self.device.type == "cuda"
            if on:
                ready(self.policy.optimizer, self.device)
            self._parts = {}, on
            self.gradient = torch.zeros((), device=self.device)
        return self._parts

    def _settle(self, after: float | None) -> None:
        """`after`: share of the round in which the driver had gone as far as it may; None: it never did. Large steps use up that distance on the first
        few batches: in a whole stage 1 the driver learned from each round 2 times instead of 8, and the critic stopped with it."""
        if after is None:
            self.ease = min(self.ease * EASING, 1.0)
        elif after <= 0.5:
            self.ease = max(self.ease / EASING, LEAST_EASE)

    def _judge(self, clip, scaled, actions, old_log_prob, advantage, returns, *more) -> torch.Tensor:
        """Works out the gradients of one batch. Returns how far the policy has moved since the experience was gathered."""
        values, log_prob, entropy = self._rate(scaled, actions)
        log_ratio = log_prob - old_log_prob
        if self.normalize_advantage and len(scaled) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        ratio = log_ratio.exp()
        gain = torch.min(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)).mean()
        loss = -gain - self.ent_coef * entropy.mean() + self.vf_coef * F.mse_loss(returns, values.flatten())
        if self.calm:
            now, later, *more = more
            loss = loss + self._jumps(now, later)
        self.policy.optimizer.zero_grad(set_to_none=True)
        (loss + self._forgotten(*more) if more else loss).backward()
        return ((ratio.detach() - 1) - log_ratio.detach()).mean()

    def _rate(self, scaled, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What `evaluate_actions` of the policy answers, from inputs that are scaled already."""
        policy = self.policy
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.half):
            to_act, to_judge = policy.mlp_extractor(scaled)
        chances = policy._get_action_dist_from_latent(to_act.float())
        return policy.value_net(to_judge.float()), chances.log_prob(actions), chances.entropy()

    def _improve(self) -> None:
        """`apart`: a critic that is far off, as after the lessons, must not make the driver's steps small."""
        rest = list(self.policy.parameters())
        if self.apart:
            critic, rest = ([p for name, p in self.policy.named_parameters() if ("value" in name) == its] for its in (True, False))
            torch.nn.utils.clip_grad_norm_(critic, self.max_grad_norm)
        self.gradient.copy_(torch.nn.utils.clip_grad_norm_(rest, self.max_grad_norm))
        before = [p.detach().clone() for p in self._of_driver()] if self.ease < 1.0 else ()
        self.policy.optimizer.step()
        with torch.no_grad():
            for p, old in zip(self._of_driver() if before else (), before):
                p.lerp_(old, 1.0 - self.ease)
        if self.least_log_std is not None:
            with torch.no_grad():
                self.policy.log_std[:2].clamp_(min=self.least_log_std)

    def _of_driver(self) -> list[torch.Tensor]:
        return [p for name, p in self.policy.named_parameters() if "value" not in name]

    def _lesson(self) -> tuple[torch.Tensor, ...]:
        """What the Apprentice adds to a batch."""
        return ()

    def _neighbours(self) -> tuple[torch.Tensor, ...]:
        """Sights and those that followed on them one step later."""
        if not self.calm:
            return ()
        picked = torch.randint(len(self._pairs[0]), (min(PAIRS, self.batch_size),), device=self.device)
        return tuple(sights[picked] for sights in self._pairs)

    def _jumps(self, now, later) -> torch.Tensor:
        """Steering must not jump: its squared change from one step to the next costs `calm`, that of the pedals a tenth.
        Without it the change grew two- to threefold while the number of cars off the road stood still."""
        now, later = (self.policy.action_net(self.policy.mlp_extractor.forward_actor(sights))[:, :2] for sights in (now, later))
        steering, pedals = (now - later).square().mean(0)
        return self.calm * (steering + 0.1 * pedals)

    def _experience(self) -> tuple[torch.Tensor, ...]:
        """The last rollout as flat columns on the learning device: car after car, as the original lays it out.
        The scaling of the inputs stands still while learning, so it is done here, once."""
        kept = self.rollout_buffer
        flat = (RolloutBuffer.swap_and_flatten(a) for a in (kept.observations, kept.actions, kept.log_probs, kept.advantages, kept.returns))
        obs, actions, *columns = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in flat)
        with torch.no_grad():
            scaled = self.policy.extract_features(obs)
        if self.calm:
            drives_on = torch.as_tensor(kept.episode_starts.reshape(self.n_steps, -1)[1:].T == 0, device=self.device)
            by_car = scaled.view(-1, self.n_steps, scaled.shape[1])
            self._pairs = by_car[:, :-1][drives_on], by_car[:, 1:][drives_on]
        return scaled, actions, *(c.flatten() for c in columns)
