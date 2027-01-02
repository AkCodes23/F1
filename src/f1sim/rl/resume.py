"""Going on with a learner: after a run was cut short, or in a next stage that builds on the driver of the last one.

best.zip and latest.zip hold a driver. Next to them, best_learner.pt and latest_learner.pt hold what learning needs besides:
critics, targets, optimisers, counters and, for a run that was cut short, where its budget stood. The replay memory is left out,
because it is hundreds of megabytes and fills again within seconds; learning waits for that. The luck of the circuits is
not kept either, so a run that was cut short ends differently from one that was not.
"""
from __future__ import annotations

from pathlib import Path

import torch
from stable_baselines3.common.save_util import recursive_getattr

from .parallel import CRITIC_FIRST, REFILL_STEPS, STAGE_STEPS
from .store import replace_file

CRITIC_STEPS = 2_500_000     # of all cars together, in which only the critic of PPO and the Apprentice learns at the start of a stage: 1% of it [E]


def learner_file(folder: Path, which: str) -> Path:
    return Path(folder) / f"{which}_learner.pt"


def keep_learner(model, folder: Path, which: str, **more) -> None:
    fresh = Path(folder) / f"{which}_learner_new.pt"
    torch.save({"learner": learner_state(model), **more}, fresh)
    replace_file(fresh, learner_file(folder, which))


def read_learner(path: Path, device: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: this run was made before learners were kept, or it never got to an exam")
    return torch.load(path, map_location=device, weights_only=True)


def learner_state(model) -> dict:
    if hasattr(model, "learner_state"):
        return model.learner_state()
    _, variables = model._get_torch_save_params()
    return {"parameters": model.get_parameters(), "variables": {name: recursive_getattr(model, name) for name in variables or ()},
            "updates": model._n_updates, "steps": model.num_timesteps, "taught": getattr(model, "taught", True),
            "driver_waits": getattr(model, "driver_waits", 0), "settling": getattr(model, "settling", False), "ease": getattr(model, "ease", 1.0)}


def load_learner(model, state: dict, same_run: bool) -> None:
    """`model`: freshly built with the settings to go on with. `same_run`: its steps go on too; a next stage counts its own."""
    if hasattr(model, "load_learner_state"):
        model.load_learner_state(state if same_run else state | {"steps": 0, "driver_waits": state["updates"] + CRITIC_FIRST})
        if not same_run:
            model.refill = min(STAGE_STEPS, model.settings.buffer_steps * 9 // 10)
        return
    model.set_parameters(state["parameters"], device=model.device)
    with torch.no_grad():
        for name, value in state["variables"].items():
            recursive_getattr(model, name).copy_(value)
    model._n_updates, model.num_timesteps = state["updates"], state["steps"] if same_run else 0
    if hasattr(model, "hold_driver"):
        model.driver_waits = state.get("driver_waits", 0) if same_run else CRITIC_STEPS
        model.ease = state.get("ease", state.get("rate_share", 1.0))
    if hasattr(model, "taught"):
        model.taught = state["taught"] or not same_run
        model.settling = same_run and state.get("settling", False)      # a copy from before 2 January 2027 does not say
    if hasattr(model, "learning_starts"):
        steps = REFILL_STEPS if same_run else min(STAGE_STEPS, model.buffer_size // model.n_envs * 9 // 10)
        model.learning_starts = model.num_timesteps + steps * model.n_envs
        model.driver_waits = state.get("driver_waits", 0) if same_run else model._n_updates + CRITIC_FIRST
