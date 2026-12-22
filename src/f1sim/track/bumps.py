"""How rough the road of each circuit is: m rms, for Ride(bumps=bumps_at).

Nobody publishes a figure. Published words only say which circuits are bumpy [R], so the order of the classes rests on them
and every size is an estimate [E]. A circuit without such words gets USUAL: a gap in what was found, not a smooth road.
Read 2026-12-20 on ordinary web pages. The shape of the waves is in sim/ride.py; the places that a published
text names are in data/runoff/bumps.json; the rest is spread evenly.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

FILE = Path(__file__).resolve().parents[3] / "data" / "runoff" / "bumps.json"

USUAL = 0.0005                       # m rms [E]
SOME, BUMPY, WORST = 0.0010, 0.0013, 0.0016  # m rms [E]


class Bumps(NamedTuple):
    roughness: float                 # m rms [E]
    said: str                        # what is published [R]
    source: str


_RACEFANS = "https://www.racefans.net/"
_MCLAREN = "https://www.mclaren.com/racing/formula-1/"

BUMPS: dict[str, Bumps] = {
    "Austin": Bumps(BUMPY, "among the roughest permanent circuits; partly laid anew in 2022 and 2024",
                    _RACEFANS + "2023/10/23/austin-track-not-f1-level-and-needs-work-to-fix-rally-car-bumps-say-drivers/"),
    "SaoPaulo": Bumps(WORST, "too bumpy after the new surface of 2024, say drivers",
                      _RACEFANS + "2024/11/08/interlagos-must-improve-very-bad-new-track-surface-for-2025-say-f1-drivers/"),
    "Singapore": Bumps(BUMPY, "one of the most severe circuits for ride (2024); much of it laid anew since, the effect unknown",
                       _MCLAREN + "2024/singapore-grand-prix/the-singapore-gp-briefing-powered-by-google-cloud/"),
    "Montreal": Bumps(BUMPY, "new surface of 2024 no smoother, still bumpy",
                      _MCLAREN + "2025/canadian-grand-prix/the-canadian-gp-briefing-powered-by-google-cloud/"),
    **{name: Bumps(SOME, "a street circuit named for its bumps by a driver (2022)",
                   "https://www.motorsport.com/f1/news/ocon-2022-f1-cars-like-go-karts-on-kerbs-in-singapore/10373818/")
       for name in ("Monaco", "Baku")},
}


@lru_cache(maxsize=1)
def _places() -> dict:
    return json.loads(FILE.read_text(encoding="utf8"))["places"]


def bump_places(circuit: str) -> tuple[tuple[float, float, float], ...]:
    """(from, to, height) in m of every place known to be bumpy."""
    return tuple((p["from"], p["to"], p["height_mm"] / 1000) for p in _places().get(circuit, ()))


def bumps_at(circuit: str) -> float:
    """m rms."""
    return BUMPS[circuit].roughness if circuit in BUMPS else USUAL
