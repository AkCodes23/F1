"""The learning algorithms and their settings. Add one here and training, evaluation and viewers know it."""
from __future__ import annotations

from dataclasses import replace

import torch

NETWORK = [256, 256]
LEARNING_RATE = 3e-4
OFF_POLICY_CARS = 64
ROLLOUT, SHORTEST = 16_384, 32   # steps of all cars together between two rounds of learning; steps of each car at least
SHARED = dict(buffer_size=400_000, batch_size=256, learning_starts=5_000, train_freq=1, gradient_steps=16, gamma=0.99)
# SAC and TQC: a graphics card learns from 4096 samples about as fast as from 256, so more cars can keep it busy.
ON_GPU = {**SHARED, "batch_size": 4096, "gradient_steps": 2}

# cars simulated together, and whether a GPU is worth using for networks this size
ALGORITHMS = {"ppo": (512, False), "sac": (512, True), "tqc": (512, True), "crossq": (64, False),
              "flashsac": (1024, True), "fasttd3": (1024, True), "apprentice": (512, False)}


# What the tuning round tries: five variants of every algorithm, so that none gets more tuning than another.
# Each is a change to the defaults in `build`. Two change the learning rate, two the work done per step.
_OFF_POLICY = {"default": {}, "fast": {"rate": 1e-3}, "slow": {"rate": 1e-4}, "wide": {"critic": 512},
               "eager": {"gradient_steps": 4}}
_PARALLEL = {"default": {}, "fast": {"rate": 1e-3}, "slow": {"rate": 1e-4}, "small_batch": {"batch": 0.5},
             "eager": {"updates_per_step": 4}}
VARIANTS: dict[str, dict[str, dict]] = {
    "ppo": {"default": {}, "fast": {"rate": 1e-3}, "slow": {"rate": 1e-4}, "small_batch": {"batch_size": 512},
            "wide": {"critic": 512}},
    "sac": _OFF_POLICY, "tqc": _OFF_POLICY, "flashsac": _PARALLEL, "fasttd3": _PARALLEL,
    # Chosen while repairing it. The default here is what that round picked as the starting point of the fix.
    "crossq": {"default": {}, "slow": {"rate": 3e-4}, "wide": {"critic": 512}, "eager": {"policy_delay": 1},
               "unnormalised": {"rate": 3e-4, "normalise": False}},
    "apprentice": {"default": {}, "brief": {"lesson_share": 0.04}, "long": {"lesson_share": 0.25}, "slow": {"rate": 1e-4},
                   "bold": {"log_std": -1.2}},
}
RATES = {"crossq": 1e-3}  # starting learning rate where it is not LEARNING_RATE


def model_class(algo: str):
    if algo in ("ppo", "sac"):
        import stable_baselines3
        return getattr(stable_baselines3, algo.upper())
    if algo == "tqc":
        from sb3_contrib import TQC
        return TQC
    if algo == "crossq":
        from .crossq import NormalisedCrossQ
        return NormalisedCrossQ
    if algo == "apprentice":
        from .apprentice import Apprentice
        return Apprentice
    from .parallel import AGENTS
    return AGENTS[algo]


def build(algo: str, env, seed: int, decay, device: str, variant: str = "default", upgraded: bool = False):
    """`decay(rate)` gives the learning-rate schedule. FlashSAC and FastTD3 bring their own.
    `upgraded`: the changes of upgrades.py, the same kinds for every algorithm."""
    cls, change = model_class(algo), dict(VARIANTS[algo][variant])
    if upgraded and algo == "crossq":
        raise ValueError("CrossQ was dropped before the upgrades and has none")
    if algo in ("flashsac", "fasttd3"):
        torch.manual_seed(seed)
        from .upgrades import parallel_changes
        settings = replace(cls.defaults, **parallel_changes(algo)) if upgraded else cls.defaults
        settings = replace(settings, cars=env.num_envs)  # the same unless --cars asks for fewer
        if "batch" in change:
            change["batch"] = int(settings.batch * change["batch"])
        return cls(env.observation_space.shape[0], env.action_space.shape[0], device, replace(settings, **change))
    common = dict(env=env, seed=seed, device=device, learning_rate=decay(change.pop("rate", RATES.get(algo, LEARNING_RATE))))
    on_policy = algo in ("ppo", "apprentice")
    value = "vf" if on_policy else "qf"
    shape = dict(net_arch={"pi": NETWORK, value: [change.pop("critic", NETWORK[0])] * 2})
    policy = "MlpPolicy"
    if upgraded:
        from .upgrades import stable_baselines_changes
        extra = stable_baselines_changes(algo, SHARED["gamma"])
        policy, shape["features_extractor_class"] = extra.pop("policy"), extra.pop("features_extractor_class")
        common |= extra
    if on_policy:
        return cls(policy, n_steps=max(ROLLOUT // env.num_envs, SHORTEST), n_epochs=8, gamma=0.99, gae_lambda=0.95, clip_range=0.2, target_kl=0.03,
                   policy_kwargs=dict(activation_fn=torch.nn.ReLU, log_std_init=-0.7, **shape),
                   **{"batch_size": 2048, **change}, **common)
    if algo == "crossq":  # its default critics (1024 wide) managed only 8 updates a second on this computer
        if not change.pop("normalise", True):
            from sb3_contrib import CrossQ as cls
        return cls("MlpPolicy", policy_kwargs=shape, **SHARED, **change, **common)
    return cls(policy, tau=0.005, policy_kwargs=shape, **{**ON_GPU, **change}, **common)
