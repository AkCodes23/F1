"""The replay memory of a run in a file, so that one that was cut off does not learn from an almost empty memory.

Situations are kept in 16-bit floats, and what came after a step is the next situation of the same car, so it is only written
down where an episode ended: a quarter of the space. Networks of 15 minutes later can learn from it as well.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .store import replace_file

NAMES = {"Replay": ("obs", "next_obs", "action", "reward", "terminated", "ended"),
         "ReplayBuffer": ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")}


def _of(model):
    """(memory, its fields, steps in it, place of the next one); None for a learner without one, or before the first step."""
    if getattr(model, "replay", None) is not None:
        kept = model.replay
        return (kept, NAMES["Replay"], kept.filled, kept._at) if kept.filled else None
    if (kept := getattr(model, "replay_buffer", None)) is not None:
        filled = kept.buffer_size if kept.full else kept.pos
        return (kept, NAMES["ReplayBuffer"], filled, kept.pos) if filled else None
    return None


def save_memory(model, path: Path) -> bool:
    if getattr(model, "_blocks", None):                  # the lessons that the Apprentice still repeats
        return _write(path, {"lessons": [tuple(part.cpu().half() for part in block) for block in model._blocks]})
    found = _of(model)
    if found is None:
        return False
    kept, (obs, later, action, reward, over, extra), filled, at = found
    size = len(getattr(kept, obs))
    order = np.arange(at - filled, at) % size            # oldest first
    get = lambda name: torch.as_tensor(getattr(kept, name)[order]).cpu()
    ended = (get(extra) if later == "next_obs" else get(over)) > 0
    ended[-1] = True                                     # the newest one has no next one
    return _write(path, {"obs": get(obs).half(), "after_end": get(later)[ended], "ended": ended, "action": get(action), "reward": get(reward),
                "over": get(over), "extra": get(extra)})


def _write(path: Path, what: dict) -> bool:
    fresh = Path(path).with_suffix(".partial")
    torch.save(what, fresh)
    replace_file(fresh, Path(path))
    return True


def load_memory(model, path: Path) -> bool:
    """False if there is none that fits. The circuits start anew, so the newest step counts as cut off there."""
    if not Path(path).exists():
        return False
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "lessons" in saved:
        if hasattr(model, "_blocks"):
            model._blocks = [tuple(part.float().to(model.device) for part in block) for block in saved["lessons"]]
        return hasattr(model, "_blocks")
    filled = len(saved["reward"])
    if hasattr(model, "make_replay"):
        model.replay = model.make_replay()
        kept, names = model.replay, NAMES["Replay"]
    elif getattr(model, "replay_buffer", None) is not None:
        kept, names = model.replay_buffer, NAMES["ReplayBuffer"]
    else:
        return False
    obs, later, action, reward, over, extra = names
    if getattr(kept, obs).shape[1:] != saved["obs"].shape[1:] or filled > len(getattr(kept, obs)):
        return False
    after = torch.empty_like(saved["obs"], dtype=torch.float32)
    after[:-1] = saved["obs"][1:].float()
    after[saved["ended"]] = saved["after_end"]
    if later == "next_obs":
        saved["extra"][-1] = 1                           # `ended`; `terminated` stays as it was
    else:                                                # `timeouts` beside `dones`: cut off unless it had really ended
        saved["extra"][-1] = 1 - saved["over"][-1] * (1 - saved["extra"][-1])
        saved["over"][-1] = 1
    for name, value in ((obs, saved["obs"].float()), (later, after), (action, saved["action"]), (reward, saved["reward"]), (over, saved["over"]), (extra, saved["extra"])):
        store = getattr(kept, name)
        store[:filled] = value.to(store.device) if isinstance(store, torch.Tensor) else value.numpy()
    if later == "next_obs":
        kept.filled, kept._at = filled, filled % kept.steps
    else:
        kept.full, kept.pos = filled == kept.buffer_size, filled % kept.buffer_size
    return True
