"""A trained driver as plain numpy, for processes that do without the learning libraries (workers.py).

It takes the network of a saved model apart into a few kinds of step. The answers differ from the model's own in the last digits.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

TWIN = "twin_"      # names of what keep_twin adds to a file


def keep_driver(model, path: Path) -> bool:
    """False if this kind of network is not known here; nothing is written then."""
    steps = _taken_apart(model)
    if steps is None:
        return False
    arrays = {f"{i:03}_{kind}_{k}": np.asarray(a, dtype=np.float32) for i, (kind, *given) in enumerate(steps) for k, a in enumerate(given or [0])}
    np.savez(path, **arrays)
    return True


def plain(model: Path) -> str:
    """The driver of a saved model as a file of keep_driver next to it. Kinds unknown here: the model itself."""
    from .evaluate import load_policy

    model = Path(model)
    path = model.with_name(f"{model.stem}_driver.npz")
    return str(path if keep_driver(load_policy(model).model, path) else model)


def keep_twin(driver: Path, car, extras=()) -> Path:
    """The same driver, asked twice: as it is and in the mirror (mirror.py). It does the mean of both answers; asking takes twice as long."""
    from .mirror import Mirror

    driver, turn = Path(driver), Mirror(car, extras)
    if driver.suffix != ".npz":
        raise ValueError(f"{driver.name}: only drivers of keep_driver can be asked twice")
    path = driver.with_name(f"{driver.stem}_twin.npz")
    with np.load(driver) as kept:
        arrays = {name: kept[name] for name in kept.files}
    np.savez(path, **arrays, **{TWIN + name: a for name, a in (("order", turn.order), ("sign", turn.sign), ("done", turn.turned))})
    return path


def read_driver(path: Path):
    """Returns act(observations) -> actions, for a file of keep_driver or a saved model."""
    if path.suffix != ".npz":
        from .evaluate import load_policy
        return load_policy(path)
    steps: dict[str, tuple] = {}
    with np.load(path) as kept:
        mirror = [kept[TWIN + name] for name in ("order", "sign", "done")] if TWIN + "order" in kept.files else None
        for name in sorted(name for name in kept.files if not name.startswith(TWIN)):
            number, kind, _ = name.split("_")
            steps[number] = (*steps.get(number, (kind,)), kept[name])

    def act(obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for kind, *given in steps.values():
            x = _STEPS[kind](x, *given)
        return x
    if mirror is None:
        return act
    order, sign, done = mirror
    return lambda obs: 0.5 * (act(obs) + act(np.asarray(obs)[..., order] * sign) * done)


def _rms(x, scale):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * scale


def _residual(x, widen, scale1, shift1, narrow, scale2, shift2):
    inner = np.maximum(x @ widen * scale1 + shift1, 0.0)
    return x + np.maximum(inner @ narrow * scale2 + shift2, 0.0)


_STEPS = {
    "scale": lambda x, by, plus: x * by + plus,
    "linear": lambda x, weight, bias: x @ weight + bias,
    "relu": lambda x, _: np.maximum(x, 0.0),
    "level": lambda x, by, plus: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * by + plus,
    "tanh": lambda x, _: np.tanh(x),
    "clip": lambda x, most: np.clip(x, -most, most),
    "residual": _residual,
    "rms": _rms,
    "first": lambda x, n: x[:, :int(n)],
}


def _taken_apart(model) -> list[tuple] | None:
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from stable_baselines3.sac.policies import SACPolicy

    from .parallel import FastTD3, FlashSAC
    from .upgrades import RunningNorm

    if isinstance(model, FastTD3) and not model.settings.normalised:
        net = model.actor
        return [_scaled(net.mean, net.var, net.least_var, 1e-4), *_layers(net.net), ("tanh",)]
    if isinstance(model, (FastTD3, FlashSAC)):
        return _flash(model.actor, model.action_size)
    policy = getattr(model, "policy", None)
    if hasattr(getattr(policy, "actor", None), "net"):      # SAC and TQC on the same networks (normed.py)
        return _flash(policy.actor.net, policy.action_space.shape[0])
    if isinstance(policy, ActorCriticPolicy):
        first, layers, last = policy.pi_features_extractor, policy.mlp_extractor.policy_net, [("clip", 1.0)]
        out = policy.action_net
    elif isinstance(policy, SACPolicy) or type(policy).__name__ in ("TQCPolicy", "NormedTQCPolicy"):
        first, layers, out, last = policy.actor.features_extractor, policy.actor.latent_pi, policy.actor.mu, [("tanh",)]
    else:
        return None
    if isinstance(first, RunningNorm):
        from .upgrades import EPSILON, INPUT_CLIP
        begin = [_scaled(first.running_mean, first.running_var, first.running_least, EPSILON), ("clip", INPUT_CLIP)]
    elif isinstance(first, FlattenExtractor):
        begin = []
    else:
        return None
    return [*begin, *_layers(layers), *_layers([out]), *last]


def _array(tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


def _scaled(mean, var, least, epsilon: float) -> tuple:
    by = 1 / np.sqrt(np.maximum(_array(var), _array(least)) + epsilon)
    return "scale", by, -_array(mean) * by


def _layers(modules) -> list[tuple]:
    from torch import nn

    kinds = {nn.Linear: lambda m: ("linear", _array(m.weight).T, _array(m.bias)), nn.ReLU: lambda m: ("relu",),
             nn.LayerNorm: lambda m: ("level", _array(m.weight), _array(m.bias))}
    return [kinds[type(m)](m) for m in modules]


def _flash(net, actions: int) -> list[tuple]:
    """The mean of a normalised policy (parallel.py, _FlashNet with one head)."""
    def norm(m) -> tuple:
        by = 1 / np.sqrt(np.maximum(_array(m.var), _array(m.least_var)) + 1e-5) * _array(m.scale)
        return by[0], (_array(m.shift) - _array(m.mean) * by)[0]
    weight = lambda m: _array(m.weight)[0].T
    none = np.zeros(1, dtype=np.float32)
    steps = [("scale", *norm(net.input_norm)), ("linear", weight(net.embed), none)]
    for widen, norm1, narrow, norm2 in net.blocks:
        steps.append(("residual", weight(widen), *norm(norm1), weight(narrow), *norm(norm2)))
    return [*steps, ("rms", _array(net.rms_scale)[0]), ("linear", weight(net.out), _array(net.bias)[0]), ("first", actions), ("tanh",)]
