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
COPY_PACE_STEP = 0.01
DEFAULT_EXTRA_ROOTS = (Path("out/cloud_runs"),)


class Entrant(NamedTuple):
    name: str
    policy: Policy | None = None
    pace: float = RULES_PACE       # share of grip for the rules when they drive this car, so that help is no gift
    tracks: tuple[str, ...] = ()   # where the model was trained
    car: str = TRAINED_CAR         # ...and on which car


def _pick_prefix(roots: tuple[Path, ...]) -> str:
    for base in roots:
        if any(base.glob(f"{RACERS}*/best.zip")) or any(base.glob(f"{RACERS}*/latest.zip")):
            return RACERS
    return ALONE


def _manifest_laps(manifest: dict, used_latest: bool) -> list[dict]:
    order = ("latest", "best") if used_latest else ("best", "latest")
    for key in order:
        entry = manifest.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("laps"), list):
            return entry["laps"]
    return []


def _load_entrant(name: str, run: Path, prefix: str, load_policy) -> Entrant | None:
    best_zip, latest_zip = run / "best.zip", run / "latest.zip"
    used_latest = not best_zip.exists()
    model_zip = latest_zip if used_latest else best_zip
    manifest_path = run / "manifest.json"
    if not model_zip.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    laps = _manifest_laps(manifest, used_latest)
    pace = min(max(_slower(laps, prefix) ** -2, LEAST_PACE), 1.0)
    tracks = tuple(manifest.get("tracks") or ())
    car = manifest.get("car") or TRAINED_CAR
    return Entrant(name, load_policy(model_zip), RULES_PACE * pace, tracks, car)


def trained_field(
    root: Path = Path("runs"),
    prefix: str | None = None,
    extra_roots: tuple[Path, ...] = DEFAULT_EXTRA_ROOTS,
) -> tuple[Entrant, ...]:
    """The fastest first, the rules last. Scans `root` then `extra_roots`, deduplicating by algorithm."""
    from f1sim.rl.evaluate import load_policy  # opens the learning library, which other races do not need

    roots = (Path(root), *(Path(r) for r in extra_roots))
    chosen = _pick_prefix(roots) if prefix is None else prefix
    found: dict[str, Entrant] = {}
    for base in roots:
        for algo, name in NAMES.items():
            if algo in found:
                continue
            entrant = _load_entrant(name, base / f"{chosen}{algo}", chosen, load_policy)
            if entrant is not None:
                found[algo] = entrant
    ordered = sorted(found.values(), key=lambda entrant: -entrant.pace)
    car = ordered[0].car if ordered else TRAINED_CAR
    return (*ordered, Entrant("Rules", car=car))


def mixed_field(
    cars: int = 16,
    root: Path = Path("runs"),
    extra_roots: tuple[Path, ...] = DEFAULT_EXTRA_ROOTS,
) -> tuple[Entrant, ...]:
    """A `cars`-car grid mixing every available trained algorithm across distinct seats, ending with Rules."""
    if cars < 1:
        raise ValueError("cars must be at least 1")
    base = trained_field(root=root, extra_roots=extra_roots)
    models = [e for e in base if e.policy is not None]
    car = base[0].car if base else TRAINED_CAR
    if not models:
        return tuple(Entrant(f"Rules {k}", car=car) for k in range(1, cars + 1))
    if cars <= len(models):
        return tuple(models[:cars])
    rules_seats = min(cars - len(models), (cars % len(models)) or 2)
    model_seats = cars - rules_seats
    min_pace = RULES_PACE * LEAST_PACE
    grid: list[Entrant] = []
    for idx in range(model_seats):
        src = models[idx % len(models)]
        copy_num = idx // len(models) + 1
        if copy_num == 1:
            grid.append(src)
        else:
            pace = max(min_pace, src.pace - COPY_PACE_STEP * (copy_num - 1))
            grid.append(Entrant(f"{src.name} {copy_num}", src.policy, pace, src.tracks, src.car))
    for k in range(1, rules_seats + 1):
        label = "Rules" if rules_seats == 1 else f"Rules {k}"
        pace = max(min_pace, RULES_PACE - COPY_PACE_STEP * (k - 1))
        grid.append(Entrant(label, pace=pace, car=car))
    return tuple(grid)


def _slower(laps: list[dict], prefix: str) -> float:
    """Lap time of a model over that of the rules; inf without a clean lap."""
    clean = [lap for lap in laps if isinstance(lap, dict) and lap.get("flying_s")]
    if not clean:
        return float("inf")
    if prefix == ALONE:
        return clean[0]["flying_s"] / EXPERT_LAP_S
    ratios = [
        lap["flying_s"] / (EXPERT_OVER_POLE * lap["reference_s"])
        for lap in clean
        if lap.get("reference_s")
    ]
    return sum(ratios) / len(ratios) if ratios else float("inf")
