"""Who races: one car for each trained algorithm, always its best model, and one for the rules as a reference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from f1sim.race.models import Policy

NAMES = {"fasttd3": "FastTD3", "apprentice": "Apprentice", "ppo": "PPO", "flashsac": "FlashSAC", "tqc": "TQC",
         "sac": "SAC", "crossq": "CrossQ"}
TRAINED_CAR = "f1-2025"    # the car of the runs ALONE; models of the simple car cannot drive it
RACERS, ALONE = "racing_", "realistic_car_"   # runs of models that trained among other cars, and of those before them
EXPERT_OVER_POLE = 1.02    # lap of the rules on the car of the races, over the real pole lap, mean of 16 circuits
EXPERT_LAP_S = 67.06       # flying lap of the rules at Spielberg, where these runs were trained
RULES_PACE, LEAST_PACE = 0.97, 0.6


class Entrant(NamedTuple):
    name: str
    policy: Policy | None = None
    pace: float = RULES_PACE       # share of grip for the rules when they drive this car, so that help is no gift
    tracks: tuple[str, ...] = ()   # where the model was trained
    car: str = TRAINED_CAR         # ...and on which car


def trained_field(root: Path = Path("runs"), prefix: str | None = None) -> tuple[Entrant, ...]:
    """The fastest first, the rules last. Algorithms without a finished model on this computer are left out. By default
    the models that trained among other cars, once there are any."""
    from f1sim.rl.evaluate import load_policy  # opens the learning library, which other races do not need

    if prefix is None:
        prefix = RACERS if any(Path(root).glob(f"{RACERS}*/best.zip")) else ALONE
    found = []
    for algo, name in NAMES.items():
        run = Path(root) / f"{prefix}{algo}"
        if not (run / "best.zip").exists() or not (run / "manifest.json").exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text())
        pace = min(max(_slower(manifest["best"]["laps"], prefix) ** -2, LEAST_PACE), 1.0)
        found.append(Entrant(name, load_policy(run / "best.zip"), RULES_PACE * pace, tuple(manifest["tracks"]), manifest["car"]))
    return (*sorted(found, key=lambda entrant: -entrant.pace), Entrant("Rules", car=found[0].car if found else TRAINED_CAR))


def _slower(laps: list[dict], prefix: str) -> float:
    """Lap time of a model over that of the rules; inf without a clean lap."""
    clean = [lap for lap in laps if lap["flying_s"]]
    if not clean:
        return float("inf")
    if prefix == ALONE:
        return clean[0]["flying_s"] / EXPERT_LAP_S
    return sum(lap["flying_s"] / (EXPERT_OVER_POLE * lap["reference_s"]) for lap in clean) / len(clean)
