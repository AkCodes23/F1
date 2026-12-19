"""Who races: one car for each trained algorithm, always its best model, and one for the rules as a reference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from f1sim.race.models import Policy

NAMES = {"fasttd3": "FastTD3", "apprentice": "Apprentice", "ppo": "PPO", "flashsac": "FlashSAC", "tqc": "TQC",
         "sac": "SAC", "crossq": "CrossQ"}
TRAINED_CAR = "f1-2025"    # the car of these runs; models of the simple car cannot drive it
EXPERT_LAP_S = 67.06       # flying lap of the rules at Spielberg, where these runs were trained
RULES_PACE, LEAST_PACE = 0.97, 0.6


class Entrant(NamedTuple):
    name: str
    policy: Policy | None = None
    pace: float = RULES_PACE       # share of grip for the rules when they drive this car, so that help is no gift
    tracks: tuple[str, ...] = ()   # where the model was trained


def trained_field(root: Path = Path("runs"), prefix: str = "realistic_car_") -> tuple[Entrant, ...]:
    """The fastest first, the rules last. Algorithms without a finished model on this computer are left out."""
    from f1sim.rl.evaluate import load_policy  # opens the learning library, which other races do not need

    found = []
    for algo, name in NAMES.items():
        run = Path(root) / f"{prefix}{algo}"
        if not (run / "best.zip").exists() or not (run / "manifest.json").exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text())
        laps = [lap["flying_s"] for lap in manifest["best"]["laps"] if lap["flying_s"]]
        pace = min(max((EXPERT_LAP_S / laps[0]) ** 2, LEAST_PACE), 1.0) if laps else LEAST_PACE
        found.append(Entrant(name, load_policy(run / "best.zip"), RULES_PACE * pace, tuple(manifest["tracks"])))
    return (*sorted(found, key=lambda entrant: -entrant.pace), Entrant("Rules"))
