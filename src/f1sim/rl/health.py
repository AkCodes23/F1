"""How a learner is doing inside, at every exam, and whether its numbers have broken.

Read between learning steps, never inside one, because a recorded step (recorded.py) must not wait for an answer.
  gradient    length of the last gradient over all weights, before PPO cuts it to its limit; for two networks that of each
  value       mean of what the critic expects, `value_most` the largest
  near_limit  share of those values within 5% of the largest that the critic can say: above a few percent its range is too small
  spread      mean spread of the actions while it explores (FastTD3: fixed for each car, not learned)
  at_stop     share of the actions of the driver itself that are as far as they can go
"""
from __future__ import annotations

import torch

LOOKED_AT = 2048     # samples
NEAR, STOP = 0.95, 0.99


class Broken(RuntimeError):
    """The learner has numbers that are none. Training on would only burn the time, and trying again would hide it."""


def _nets(model) -> dict[str, torch.nn.Module]:
    return {"policy": model.policy} if hasattr(model, "policy") else {"actor": model.actor, "critic": model.critic}


def check(model) -> None:
    """Raises Broken if any weight is not a finite number."""
    for name, net in _nets(model).items():
        weights = [t.detach() for t in net.state_dict().values() if t.is_floating_point()]
        if not bool(torch.stack([t.isfinite().all() for t in weights]).all()):
            raise Broken(f"weights of the {name} are not finite")


def _length(net) -> float | None:
    found = [p.grad.detach() for p in net.parameters() if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in found]))) if found else None


@torch.no_grad()
def health(model) -> dict[str, float | None]:
    if hasattr(model, "policy"):
        return _of_ppo(model) if hasattr(model, "rollout_buffer") else {"gradient_policy": _length(model.policy)}
    found = {f"gradient_{name}": _length(net) for name, net in _nets(model).items()}
    if model.replay is None or not model.replay.filled:
        return found
    state = model.device, torch.get_rng_state(), torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None
    obs, action = model.replay.sample(LOOKED_AT)[:2]
    value, limit = model.expected(obs, action), model.settings.value_range[1]
    found |= {"value": float(value.mean()), "value_most": float(value.max()),
              "near_limit": float((value.abs() > NEAR * limit).float().mean()), "spread": model.spread(obs),
              "at_stop": float((model._mean_action(obs).abs() > STOP).float().mean())}
    torch.set_rng_state(state[1])             # looking must not change what is learned
    if state[2] is not None:
        torch.cuda.set_rng_state(state[2], model.device)
    return found


def _of_ppo(model) -> dict[str, float | None]:
    kept, size = model.rollout_buffer, getattr(model, "gradient", None)
    actions = kept.actions[-1]
    return {"gradient_policy": None if size is None else float(size), "value": float(kept.values.mean()), "value_most": float(kept.values.max()),
            "spread": float(model.policy.log_std.exp().mean()), "at_stop": float((abs(actions) > STOP).mean())}
