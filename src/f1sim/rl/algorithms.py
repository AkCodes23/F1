"""The learning algorithms and their settings. Add one here and training, evaluation and viewers know it."""
from __future__ import annotations

import os
from dataclasses import replace

import torch

NETWORK = [256, 256]
LEARNING_RATE = 3e-4
FINAL_RATE_SHARE = 0.05    # of the learning rate that is left at the end, where it falls
# A stage that builds on another one began at the full rate, 20 times what the driver had been finished with. Within 1 to 2 million steps of learning
# 45 to 82% of the cars went off a minute, from 2 to 3%. Now it begins with the rate that the stage before ended with.
# The critic learns alone until about 2.5% of the time (parallel.py), and only then does the rate rise, or the driver would begin at a multiple of it.
LATER_RATE, WAIT, RISE = 0.5, 0.03, 0.13     # the highest share of the rate in such a stage; the shares of the time in which it rises [E]


def later_share(progress: float) -> float:
    """Share of the learning rate in a stage that builds on another one."""
    if progress < RISE:
        return FINAL_RATE_SHARE + (LATER_RATE - FINAL_RATE_SHARE) * max(progress - WAIT, 0.0) / (RISE - WAIT)
    return max(FINAL_RATE_SHARE, LATER_RATE * (1 - (progress - RISE) / (1 - RISE)))
GAMMA = 0.99
OFF_POLICY_CARS = 64
# Rounds of 16,384 steps judge a driver too roughly once it tries little: in stage 1 of 1 January 2027 two of three PPO runs got worse again from half time on,
# up to 96% of cars off a minute, and all three Apprentices lost what their lessons had taught. `rollout`: steps of
# all cars together between two rounds of learning.
LARGE_ROUNDS = dict(rollout=245_760, batch_size=8192, target_kl=0.01)
# PPO has no lessons to forget, so each round may take it further. CALM: price on steering that jumps (quick_ppo.py), for both. Without it the Apprentice's
# steering swung four times as much by three quarters of stage 1, and half of its laps were not finished; from there 24 million steps with it took the cars
# that go off from 11 to 6% a minute.
BOLDER_ROUNDS, CALM = 0.02, 1.0
SHORTEST, LONGEST = 32, 512     # steps of each car in such a round
SHARED = dict(buffer_size=400_000, batch_size=256, learning_starts=5_000, train_freq=1, gradient_steps=16, gamma=GAMMA)
# SAC and TQC: a graphics card learns from 4096 samples about as fast as from 256, so more cars can keep it busy.
ON_GPU = {**SHARED, "batch_size": 4096, "gradient_steps": 2}
# Upgraded, both learn on FlashSAC's networks (normed.py), with its batch, target speed and share of chance.
NORMALISED = {**SHARED, "batch_size": 1024, "gradient_steps": 1, "tau": 0.01, "target_entropy": -1.0}

# CrossQ: many cars, few but large updates. Its temperature starts low: from the usual 1.0 the reward for being random outweighs
# that of driving until thousands of updates have passed. It aims for as much chance as FlashSAC; the usual -4 left too little to learn from.
CROSSQ = {**SHARED, "batch_size": 2048, "gradient_steps": 2, "ent_coef": "auto_0.01", "target_entropy": -1.0}

# cars simulated together, and whether a GPU is worth using for networks this size. PPO learns twice as fast on one since
# quick_ppo.py (RTX 5050 Laptop: 31,300 instead of 14,800 steps a second); CrossQ was never timed there, only on processors.
ALGORITHMS = {"ppo": (512, True), "sac": (512, True), "tqc": (512, True), "crossq": (512, False),
              "flashsac": (1024, True), "fasttd3": (1024, True), "apprentice": (512, True)}

# What exploring is worth to SAC and TQC at the start; they adjust it, but slowly. The usual 1 made it worth far more than all driving
# (rewards are about 0.01 a step) for millions of steps. FlashSAC starts with the same.
TEMPERATURE = 0.01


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
    "crossq": {"default": {}, "slow": {"rate": 1e-4}, "fast": {"rate": 1e-3}, "wide": {"critic": 512}, "eager": {"policy_delay": 1}},
    "apprentice": {"default": {}, "brief": {"lesson_share": 0.04}, "long": {"lesson_share": 0.25}, "slow": {"rate": 1e-4},
                   "bold": {"log_std": -1.2}},
}
RATES = {"crossq": 3e-4}  # starting learning rate where it is not LEARNING_RATE


def model_class(algo: str):
    if algo == "ppo":
        from .quick_ppo import QuickPPO
        return QuickPPO
    if algo == "sac":
        from .quick_sac import QuickSAC
        return QuickSAC
    if algo == "tqc":
        from .quick_sac import QuickTQC
        return QuickTQC
    if algo == "crossq":
        from .crossq import NormalisedCrossQ
        return NormalisedCrossQ
    if algo == "apprentice":
        from .apprentice import Apprentice
        return Apprentice
    from .parallel import AGENTS
    return AGENTS[algo]


PEDALS = 2            # steering and pedals; further actions are switches (race/cockpit.py)
# How much of what comes later PPO credits to an action, per step. With the usual 0.95 the gradient of a whole round of a driver that stood still was noise.
CREDIT, LEAST_LOG_STD = 0.8, -2.3       # the second: steering and pedals are always tried out at least 10% wide
SWITCH_LOG_STD = -1.49    # 14% of the tries of a switch leave the middle third. FastTD3 does that by itself; PPO tried half, the Apprentice 1%


def _has_matrix_units() -> bool:
    """Whether the processor multiplies matrices of 16-bit floats by itself (AMX)."""
    try:
        with open("/proc/cpuinfo") as file:
            return "amx_bf16" in file.read()
    except OSError:
        return False


def _records(device: str) -> bool:
    """On a graphics card, learning steps are one piece of work (recorded.py), unless F1SIM_RECORDED=0 turns that off."""
    return str(device).startswith("cuda") and os.environ.get("F1SIM_RECORDED", "1") != "0"


def build(algo: str, env, seed: int, decay, device: str, variant: str = "default", upgraded: bool = False,
          steady: bool = False, gamma: float = GAMMA, least_spread: float = 0.0,
          keep_lessons: float = 0.0):
    """`decay(rate)` gives the learning-rate schedule. FlashSAC and FastTD3 bring their own.
    `upgraded`: the changes of upgrades.py, the same kinds for every algorithm. `steady`: their learning rates fall as far as
    those of the others. `gamma`: how far ahead a driver looks; at 20 steps a second 0.99 is about 5 s and 0.995 about 10 s.
    `least_spread`: with `upgraded`, an input counts as spread out at least this much.
    `keep_lessons`: see apprentice.py."""
    cls, change = model_class(algo), dict(VARIANTS[algo][variant])
    if algo in ("flashsac", "fasttd3"):
        torch.manual_seed(seed)
        from .upgrades import parallel_changes
        settings = replace(cls.defaults, **parallel_changes(algo, least_spread)) if upgraded else cls.defaults
        settings = replace(settings, cars=env.num_envs)  # the same unless --cars asks for fewer
        settings = replace(settings, gamma=gamma, switches=max(env.action_space.shape[0] - PEDALS, 0) if upgraded else 0)
        if algo == "fasttd3" and gamma > GAMMA:   # what a driver can still win grows with how far ahead it looks; FlashSAC scales it
            settings = replace(settings, value_range=tuple((1 - GAMMA) / (1 - gamma) * v for v in settings.value_range))
        if steady:
            settings = replace(settings, final_rate_share=FINAL_RATE_SHARE)
        settings = replace(settings, recorded=_records(device))
        # 9% faster for FastTD3 on a graphics card, 2% for FlashSAC, no more than the noise. Processors with matrix units need less than half the time.
        if algo == "fasttd3" and str(device).startswith("cuda") or str(device) == "cpu" and _has_matrix_units():
            settings = replace(settings, half=True)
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
        extra = stable_baselines_changes(algo, gamma, least_spread)
        policy = extra.pop("policy")
        shape |= extra.pop("policy_kwargs")
        common |= extra
    if on_policy:
        from .quick_ppo import LinkedTries
        if algo == "apprentice":
            change["keep_lessons"] = keep_lessons
        rounds = dict(LARGE_ROUNDS)
        if algo == "ppo" and upgraded:
            rounds["target_kl"] = BOLDER_ROUNDS
        steps = max(SHORTEST, min(rounds.pop("rollout") // env.num_envs, LONGEST))
        model = cls(policy, n_steps=steps, n_epochs=8, gamma=gamma, gae_lambda=CREDIT if upgraded else 0.95, clip_range=0.2,
                   policy_kwargs=dict(activation_fn=torch.nn.ReLU, log_std_init=-0.7, **shape),
                   **{**rounds, **change}, **common)
        model.recorded, model.thorough = _records(device), True
        model.half = str(device) == "cpu" and _has_matrix_units()
        if upgraded:
            model.policy.action_dist = LinkedTries(env.action_space.shape[0])
            model.least_log_std, model.apart = LEAST_LOG_STD, True
            model.switch_log_std = SWITCH_LOG_STD
            model.calm = CALM
            with torch.no_grad():
                model.policy.log_std[PEDALS:] = SWITCH_LOG_STD
        return model
    if algo == "crossq":  # its default critics (1024 wide) managed only 8 updates a second on this computer
        on_flash = dict(batch_size=1024, gradient_steps=1) if "least_spread" in shape else {}     # the networks of normed.py
        model = cls(policy, policy_kwargs=shape, **{**CROSSQ, **on_flash, "gamma": gamma, **change}, **common)
        model.half = str(device) == "cpu" and _has_matrix_units()
        return model
    usual = ON_GPU
    if upgraded:
        common["ent_coef"] = f"auto_{TEMPERATURE}"
        usual = NORMALISED
        if "gradient_steps" in change:      # the variant that learns twice as often as usual
            change["gradient_steps"] = 2
    model = cls(policy, policy_kwargs=shape, **{"tau": 0.005, **usual, "gamma": gamma, **change}, **common)
    if upgraded:
        model.half = str(device) == "cpu" and _has_matrix_units()
    return model
