"""Re-export of f1sim.race.field for backward compatibility with viewer callers."""
from f1sim.race.field import (
    ALONE,
    EXPERT_LAP_S,
    EXPERT_OVER_POLE,
    LEAST_PACE,
    NAMES,
    RACERS,
    RULES_PACE,
    TRAINED_CAR,
    Entrant,
    _slower,
    trained_field,
)

__all__ = [
    "ALONE",
    "EXPERT_LAP_S",
    "EXPERT_OVER_POLE",
    "LEAST_PACE",
    "NAMES",
    "RACERS",
    "RULES_PACE",
    "TRAINED_CAR",
    "Entrant",
    "_slower",
    "trained_field",
]
