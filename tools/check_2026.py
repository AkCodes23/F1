"""Ideal laps of the car of 2026 against the pole laps of 2026, next to the same for the car and the laps of 2025.

    PYTHONPATH=src python tools/check_2026.py [--lines folder of fast lines]

Nothing was fitted to these laps. An ideal lap has no driver, so it should be a little quicker than the real one; what the
rules of 2026 cost is the better test: the ratio of the two years, in which errors of the shared car drop out. Both cars drive
the 2025 car's fastest line. Poles of 2026 [R]; whether the road was as good as in 2025 is not known.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from f1sim.car.condition_params import ConditionParams
from f1sim.car.params import HillsAlong, speed_profile
from f1sim.car.race_car import CORRECTED, NEXT, race_car
from f1sim.car.rules_2026 import ELECTRIC_W, STORE_J, electric_limit, straight_zones
from f1sim.sim.motor_2026 import ideal_lap
from f1sim.track.fast_line import CACHE, cached_fast_line
from f1sim.track.road import load_road
from f1sim.validate import FITTED_ON, real_lap
from f1sim.validate_car import REAL_MARGIN_M, ideal_along

# s; fia.com: qualifying classifications 2026_01_aus, 2026_03_jpn, 2026_08_aut, and its reports on the poles of the others
POLES_2026 = {"Monza": 81.786, "Budapest": 77.207, "Spielberg": 66.113, "Melbourne": 78.518, "Spa": 104.361,
              "Silverstone": 88.111, "Suzuka": 88.778}


def both(circuit: str, lines: Path) -> dict[str, float]:
    old, new = race_car(CORRECTED, circuit), race_car(NEXT, circuit)
    road = load_road(circuit, old)
    line, hills = cached_fast_line(road, old, REAL_MARGIN_M, lines), None
    hills = HillsAlong(road, line)
    zones = straight_zones(line, new, speed_profile(line, new, None, hills)[0])
    p = new.power_unit(ConditionParams())
    v, seconds, motor, _ = ideal_lap(line, new, p, zones, hills, STORE_J)
    dt = 2 * np.append(np.diff(line.s), line.length - line.s[-1]) / (v + np.roll(v, -1))
    return {"old": ideal_along(circuit, old, line).lap_s, "new": seconds, "race": ideal_lap(line, new, p, zones, hills)[1],
            "top": 3.6 * v.max(), "motor_mj": float((np.maximum(motor, 0) * electric_limit(v) * dt).sum() / 1e6),
            "full_s": float(dt[motor > 0].sum()), "open": float(dt[zones].sum()), "flat_kw": 0.88e-3 * ELECTRIC_W}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuits", nargs="+", default=list(POLES_2026))
    parser.add_argument("--lines", type=Path, default=CACHE)
    args = parser.parse_args()
    print(f"{'circuit':12}{'2025: ideal':>12}{'real':>8}{'ratio':>7}{'2026: ideal':>13}{'pole':>8}{'ratio':>7}"
          f"{'slower by: ours':>17}{'real':>7}{'top km/h':>10}{'motor MJ':>10}{'lap after lap':>15}")
    gaps = []
    for c in args.circuits:
        r, was, now = both(c, args.lines), real_lap(c).time_s, POLES_2026[c]
        ours, real = r["new"] / r["old"] - 1, now / was - 1
        gaps.append((r["old"] / was - 1, r["new"] / now - 1, ours - real))
        print(f"{c:12}{r['old']:12.2f}{was:8.2f}{r['old'] / was:7.3f}{r['new']:13.2f}{now:8.2f}{r['new'] / now:7.3f}"
              f"{ours:17.1%}{real:7.1%}{r['top']:10.0f}{r['motor_mj']:10.1f}{r['race']:15.2f}{'  fitted in 2025' if c in FITTED_ON else ''}")
    a = np.array(gaps)
    print(f"mean error 2025 {a[:, 0].mean():+.1%}, 2026 {a[:, 1].mean():+.1%} (mean size {np.abs(a[:, 1]).mean():.1%}); "
          f"what the rules cost: {a[:, 2].mean():+.1%} against the real one, mean size {np.abs(a[:, 2]).mean():.1%}")


if __name__ == "__main__":
    main()
