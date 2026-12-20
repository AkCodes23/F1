"""Which cars of a field are in one team. The first cars of all teams come first, then the second ones, in the same order.

Up to 16 cars make the eight teams of the race window, more than that the eleven of a full grid.
"""
from __future__ import annotations

import numpy as np

SMALL, FULL = 8, 11     # teams
MOST = 2 * FULL         # cars


def team_count(cars: int) -> int:
    return SMALL if cars <= 2 * SMALL else FULL


def team_of(c: int, cars: int) -> int:
    return c % team_count(cars)


def team_mates(cars: int) -> np.ndarray:
    """The other car of each car's team, -1 where there is none."""
    teams = team_count(cars)
    mate = (np.arange(cars) + teams) % (2 * teams)
    return np.where(mate < cars, mate, -1)
