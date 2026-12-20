"""Telemetry channels that only a race has: Telemetry(race.sim, extra=race_channels(race))."""
from __future__ import annotations

import numpy as np

from f1sim.sim.dynamics import COND
from f1sim.sim.telemetry import Channel


def race_channels(race) -> tuple[Channel, ...]:
    order = lambda: race.order  # replaced at every step
    lost = lambda name: lambda p: 100 * (1 - race.sim.cond[:, COND[name]])
    listed = (
        Channel("position", "race", "", "place now; empty for a car that is out",
                lambda p: _known(order().position, order().position > 0)),
        Channel("gap_ahead", "race", "s", "to the car ahead, at this car's speed",
                lambda p: _known(order().gap_ahead_s, order().position > 1)),
        Channel("gap_behind", "race", "s", "to the car behind, at that car's speed", lambda p: _gap_behind(order())),
        Channel("gap_leader", "race", "s", "to the leader, at this car's speed",
                lambda p: _known(order().gap_leader_s, order().position > 1)),
        Channel("laps_to_go", "race", "", "laps left, with the one being driven",
                lambda p: np.maximum(race.laps - race.laps_done, 0)),
        Channel("drs_allowed", "race", "", "1 inside a zone after being within a second at its detection line",
                lambda p: race.sim.drs_allowed),
        Channel("tow", "race", "%", "drag saved in the slipstream", lost("drag")),
        Channel("dirty_air", "race", "%", "downforce lost behind other cars, both axles", lambda p: _dirty_air(race)),
        Channel("passes", "race", "", "places gained by overtaking", lambda p: race.passes),
        Channel("contacts", "race", "", "touches with other cars", lambda p: race.hits),
    )
    if race.pits is None:
        return listed
    pits = race.pits
    return (*listed,
            Channel("pit_stops", "race", "", "stops made", lambda p: pits.stops),
            Channel("in_pit", "race", "", "1 in the pit lane", lambda p: pits.inside),
            Channel("pit_call", "race", "", "tyre the car will stop for, numbered as `compound`; empty when not called in",
                    lambda p: _known(pits.calls, pits.calls >= 0)))


def _known(values, known) -> np.ndarray:
    return np.where(known, values, np.nan)


def _gap_behind(order) -> np.ndarray:
    """The gap that the next car down the order reports."""
    by_place = np.full(len(order.position) + 2, np.nan)
    follows = order.position > 1
    by_place[order.position[follows]] = order.gap_ahead_s[follows]
    return _known(by_place[order.position + 1], order.position > 0)


def _dirty_air(race) -> np.ndarray:
    """% of the whole car's downforce lost; the front may lose more than the rear (race/wake.py `axles`)."""
    front, cond = race.sim.car.aero_front, race.sim.cond
    return 100 * (1 - (front * cond[:, COND["lift_front"]] + (1 - front) * cond[:, COND["lift_rear"]]))
