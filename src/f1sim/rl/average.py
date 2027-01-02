"""A driver averaged over the last stretch of its training.

A learner on the limit swings: one version laps cleanly and the next one goes off. The mean of its weights over the last few
minutes swings less. The learner itself goes on with its own weights; only the driver that is examined and kept is the mean.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch

SPAN = 0.02        # of the budget that the mean reaches back over: 48 s of 40 minutes [E]
EARLY = 0.2        # ...and at most this share of the way so far, or the start would count for too long [E]


def driver_net(model) -> torch.nn.Module:
    """The network that drives: of Stable-Baselines3 models with the critic, which their files hold as well."""
    return model.policy if hasattr(model, "policy") else model.actor


class Average:
    def __init__(self, model, builds_on: bool = False):
        """`builds_on`: the driver comes from an earlier stage, so its start counts like any other time."""
        self._early = math.inf if builds_on else EARLY
        self._live = [t for t in driver_net(model).state_dict(keep_vars=True).values() if t.is_floating_point()]
        self.mean = [t.detach().clone() for t in self._live]
        self._seen = 0.0

    def follow(self, progress: float) -> None:
        """Call after every step, with the share of the budget that is used up."""
        span = min(SPAN, self._early * progress) if progress > 0 else 0.0
        share = 1.0 if span <= 0 else 1 - math.exp(-(progress - self._seen) / span)
        self._seen = progress
        with torch.no_grad():
            torch._foreach_lerp_(self.mean, [t.detach() for t in self._live], share)

    @contextmanager
    def driving(self):
        """Inside, the model drives and is saved with the mean of its weights."""
        own = [t.detach().clone() for t in self._live]
        self._put(self.mean)
        try:
            yield
        finally:
            self._put(own)

    def _put(self, values) -> None:
        with torch.no_grad():
            for live, value in zip(self._live, values, strict=True):
                live.copy_(value)

    def state(self) -> dict:
        return {"mean": self.mean, "seen": self._seen}

    def load(self, state: dict) -> None:
        with torch.no_grad():
            for mean, kept in zip(self.mean, state["mean"], strict=True):
                mean.copy_(kept)
        self._seen = state["seen"]
