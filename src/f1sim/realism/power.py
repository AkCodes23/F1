"""Power at the wheels at full throttle, by how long the throttle has been open, in the mode in which the car races.

Real: OpenF1 race laps, drag taken out with the qualifying laps of the same cars and scaled so that their qualifying power is the 625 kW
of our car (docs/CALIBRATION.md, "Power unit"). Ours: one flying lap of the rule-based driver on each circuit with every effect on.
"""
from __future__ import annotations

import numpy as np

from f1sim.validate import FITTED_ON
from f1sim.validate_car import CHECK

from .figures import figure, missing

SPANS = ((0, 2), (2, 4), (4, 6), (6, 9), (9, 99))                    # s since the throttle opened
NAMES = ("0 to 2 s", "2 to 4 s", "4 to 6 s", "6 to 9 s", "over 9 s")
WHOLE = "whole lap"
REAL_KW = {"fit": (590, 614, 612, 594, 574, 600), "check": (601, 596, 571, 582, 536, 599)}  # [M], the last is WHOLE
END_KW = (536.0, 574.0)      # what is measured over 9 s: a single sample on the check circuits, 37 on the fit circuits
LIMIT_KW = 15.0              # [E]
RESOLUTION_KW = 10.0         # [M] uncertainty of the race power of the 4 check cars
FLYING = 3                   # the lap that is measured: before it the charge is still settling
OPEN = 0.98                  # pedal from which the throttle counts as open [E]
LONGEST_S = 600.0
SOURCE = "OpenF1 race laps of 7 (fit) and 4 (check) cars, docs/CALIBRATION.md, Power unit [M]"


def driven_power(circuit: str) -> dict[str, np.ndarray] | None:
    """kW of every control step at full throttle of one flying lap by span; None when the car did not get that far."""
    from f1sim.car.race_car import race_car
    from f1sim.sim.batch import BatchSim
    from f1sim.sim.climate import circuit_weather
    from f1sim.sim.dynamics import FORCE
    from f1sim.sim.expert import ExpertDriver
    from f1sim.sim.full import all_effects
    from f1sim.sim.power_unit import PowerUnit

    from .lap import CAR
    effects = all_effects(circuit_weather(circuit), 0, corrected=True)
    sim = BatchSim([circuit], 1, race_car(CAR, circuit), wearing=True, effects=effects)
    next(e for e in effects if isinstance(e, PowerUnit)).set_mode(slice(None), ers="race")
    driver, since, rows = ExpertDriver(sim), 0.0, []
    while sim.laps[0] <= FLYING:
        if sim.off[0] or sim.t[0] > LONGEST_S:
            return None
        sim.step(driver.act())
        since = since + sim.dt if sim.last_pedal[0] >= OPEN else 0.0
        if since and sim.laps[0] == FLYING:
            rows.append((since, sim.force[0, FORCE["engine_w"]] / 1e3))
    return by_span(np.array(rows))


def by_span(rows: np.ndarray) -> dict[str, np.ndarray]:
    """`rows`: s since the throttle opened, kW."""
    out = {name: rows[(rows[:, 0] > a) & (rows[:, 0] <= b), 1] for name, (a, b) in zip(NAMES, SPANS)}
    return out | {WHOLE: rows[:, 1]}


def end_figure(circuit: str, driven: dict | None) -> dict:
    what = "power at the end of long straights"
    if driven is None:
        return missing("power", what, circuit, "kW", "our driver did not finish his laps", SOURCE)
    if not len(driven[NAMES[-1]]):
        return missing("power", what, circuit, "kW", "no straight here is held flat out for 9 s", SOURCE)
    return _end(circuit, [float(driven[NAMES[-1]].mean())])


def _end(where: str, ours: list[float]) -> dict:
    """The miss counts from the nearer end of the measured range."""
    pairs = [(float(np.clip(x, *END_KW)), x) for x in ours]
    return figure("power", "power at the end of long straights", where, "kW", pairs, limit=LIMIT_KW, resolution=RESOLUTION_KW, source=SOURCE,
                  relative=False, note=f"over 9 s at full throttle; real {END_KW[0]:.0f} to {END_KW[1]:.0f} kW, the miss is from the nearer end")


def group_figures(driven: dict[str, dict]) -> list[dict]:
    """Every span over the circuits of the two groups that were measured, and the end of straights over all circuits."""
    out = []
    for group, circuits in (("fit", FITTED_ON), ("check", CHECK)):
        there = [driven[c] for c in circuits if driven.get(c)]
        for name, real in zip((*NAMES, WHOLE), REAL_KW[group]):
            what, samples = f"power, {name}", np.concatenate([d[name] for d in there]) if there else np.zeros(0)
            single = " Real: one sample." if group == "check" and name == NAMES[-1] else ""
            out.append(figure("power", what, group, "kW", [(real, float(samples.mean()))], limit=LIMIT_KW, resolution=RESOLUTION_KW, source=SOURCE,
                              relative=False, note=f"since the throttle opened.{single}") if len(samples)
                       else missing("power", what, group, "kW", f"none of {', '.join(circuits)} was measured", SOURCE))
    ends = [float(d[NAMES[-1]].mean()) for d in driven.values() if d and len(d[NAMES[-1]])]
    return out + ([_end("all circuits", ends)] if ends else [])
