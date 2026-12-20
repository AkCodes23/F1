"""The replay memory of FastTD3 and FlashSAC: the last transitions of every car, kept on the learning device."""
from __future__ import annotations

import torch
from torch import Tensor


class Replay:
    """The last `steps` transitions of every car. With `n_step` above 1, samples carry the rewards of up to
    `n_step` steps, stopping where an episode ended, and the discount that belongs to the state after them."""

    def __init__(self, steps: int, cars: int, obs_size: int, action_size: int, device, gamma: float = 0.99, n_step: int = 1):
        if n_step < 1 or n_step >= steps:
            raise ValueError(f"n_step must be from 1 to {steps - 1}, not {n_step}")
        make = lambda *size: torch.zeros((steps, cars, *size), device=device)
        self.obs, self.next_obs, self.action = make(obs_size), make(obs_size), make(action_size)
        self.reward, self.terminated, self.ended = make(), make(), make()
        self.steps, self.cars, self.filled, self._at = steps, cars, 0, 0
        self.gamma, self.n_step = gamma, n_step

    def add(self, obs, action, reward, next_obs, terminated, truncated=None) -> None:
        ended = terminated if truncated is None else torch.maximum(terminated, truncated)
        for store, value in ((self.obs, obs), (self.action, action), (self.reward, reward),
                             (self.next_obs, next_obs), (self.terminated, terminated), (self.ended, ended)):
            store[self._at] = value
        self._at = (self._at + 1) % self.steps
        self.filled = min(self.filled + 1, self.steps)

    def sample(self, count: int) -> tuple[Tensor, ...]:
        """obs, action, reward, next_obs and the discount of the value of next_obs (0 where the episode ended)."""
        if self.n_step == 1:
            device = self.obs.device
            i = torch.randint(self.filled, (count,), device=device), torch.randint(self.cars, (count,), device=device)
            return self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.gamma * (1 - self.terminated[i])
        return self._sample_n(count)

    def _sample_n(self, count: int) -> tuple[Tensor, ...]:
        device, n = self.obs.device, self.n_step
        usable = max(self.filled - n + 1, 1)  # the newest steps have not seen all their followers yet
        oldest = (self._at - self.filled) % self.steps
        t = (oldest + torch.randint(usable, (count,), device=device)) % self.steps
        car = torch.randint(self.cars, (count,), device=device)
        later = (t[:, None] + torch.arange(n, device=device)) % self.steps                 # (count, n)
        ended = self.ended[later, car[:, None]]
        # step k counts while no episode ended before it; the last step that counts gives next_obs
        counts = torch.cat([torch.ones(count, 1, device=device), 1 - ended[:, :-1]], 1).cumprod(1)
        powers = self.gamma ** torch.arange(n, device=device, dtype=torch.float32)
        reward = (self.reward[later, car[:, None]] * powers * counts).sum(1)
        last = later[torch.arange(count, device=device), counts.sum(1).long() - 1]
        discount = self.gamma ** counts.sum(1) * (1 - self.terminated[last, car])
        return self.obs[t, car], self.action[t, car], reward, self.next_obs[last, car], discount
