"""A figure of the report: what is real, what is ours, how large the miss is and whether that is good enough.

`error` is the mean of ours against real with its sign, `size` the mean size of the single errors, so that a corner that is
too fast cannot hide one that is too slow. The verdict goes by `size`. `resolution` is how far one single event could be off
through the data alone, in the same unit. `unsure`: another verdict would be possible within that resolution.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

PASS, FAIL, INFO, MISSING = "pass", "FAIL", "info", "no data"
DIGITS = 4

# How large a miss may be. The 3% of the lap is the owner's; all others are estimates [E] of what a viewer would not notice.
LIMITS = {"lap": 3.0,            # %
          "corner speed": 5.0,   # % of the slowest speed
          "corner time": 5.0,    # % of the time from 50 m before to 50 m after
          "top speed": 5.0,      # km/h at the end of a straight
          "brake point": 10.0,   # m
          "braking": 10.0,       # % of the time of a stop between two speeds
          "traction": 10.0,      # % of the time to drive out between two speeds
          "hardest braking": 10.0}  # %


def figure(section: str, what: str, where: str, unit: str, pairs: Sequence[tuple[float, float]], *, limit: float | None,
           resolution: float | None, source: str, relative: bool = True, note: str = "") -> dict:
    """`pairs`: (real, ours) of every event. With `relative` errors are in %, otherwise in `unit`."""
    pairs = [(float(r), float(o)) for r, o in pairs if math.isfinite(r) and math.isfinite(o)]
    head = {"id": f"{section}/{where}/{what}", "section": section, "what": what, "where": where, "unit": unit}
    if not pairs:
        return missing(section, what, where, unit, note or "no event that both laps have", source)
    gaps = [100 * (o / r - 1) if relative else o - r for r, o in pairs]
    size = sum(map(abs, gaps)) / len(gaps)
    verdict = INFO if limit is None else PASS if size <= limit else FAIL
    return head | {
        "real": _round(sum(r for r, _ in pairs) / len(pairs)), "ours": _round(sum(o for _, o in pairs) / len(pairs)),
        "error": _round(sum(gaps) / len(gaps)), "size": _round(size), "error_unit": "%" if relative else unit,
        "limit": limit, "resolution": _round(resolution), "events": len(pairs), "verdict": verdict,
        "unsure": bool(limit is not None and resolution is not None and abs(size - limit) <= resolution),
        "source": source, "note": note}


def missing(section: str, what: str, where: str, unit: str, why: str, source: str = "") -> dict:
    return {"id": f"{section}/{where}/{what}", "section": section, "what": what, "where": where, "unit": unit, "real": None,
            "ours": None, "error": None, "size": None, "error_unit": "", "limit": None, "resolution": None, "events": 0,
            "verdict": MISSING, "unsure": False, "source": source, "note": why}


def _round(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), DIGITS) + 0.0  # + 0.0: no minus zero
