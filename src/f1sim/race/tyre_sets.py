"""The sets of tyres that a car may use on a weekend, and how worn each one is.

[R] FIA 2025 Sporting Regulations 30.2 and 30.5: 13 dry sets, 2 hard, 3 medium and 8 soft, of which two go back after each
    practice session; on a weekend with a sprint 12, of which one goes back after practice and three before qualifying (2 hard, 4 medium and
    6 soft: formula1.com on the 2025 Chinese Grand Prix). In sprint qualifying a new medium set for each of the first two segments and a
    soft one for the last. One soft set is kept for the last segment of qualifying.
[E] which sets go back: practice takes softs first and then what the race will not need.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from f1sim.car.condition_params import HARD, INTERMEDIATE, MEDIUM, SOFT, WET

ALLOCATION = {False: {HARD: 2, MEDIUM: 3, SOFT: 8}, True: {HARD: 2, MEDIUM: 4, SOFT: 6}}    # with a sprint or without [R]
RETURNED = {False: 6, True: 4}                     # before qualifying [R]
FOR_QUALIFYING = {False: {HARD: 1, MEDIUM: 2, SOFT: 4}, True: {HARD: 1, MEDIUM: 2, SOFT: 5}}     # what is left then [E]
FOR_SPRINT = {HARD: 2, MEDIUM: 4, SOFT: 5}         # after the only practice session, before sprint qualifying [E]
WET_SETS = {INTERMEDIATE: 4, WET: 3}               # [R] as pit_box.SETS
RUN_OUT = 0.5                                      # wear above which a set is not worth keeping [E]


@dataclass(frozen=True)
class TyreSet:
    compound: int
    front: float = 0.0     # wear, 0 new
    rear: float = 0.0
    laps: float = 0.0

    @property
    def wear(self) -> float:
        return max(self.front, self.rear)


class TyreSets:
    """`left[car]`: the sets that a car still has."""

    def __init__(self, cars: int, counts: dict[int, int]):
        counts = counts | WET_SETS
        self.left = [[TyreSet(kind) for kind, n in counts.items() for _ in range(n)] for _ in range(cars)]

    def take(self, c: int, compound: int) -> TyreSet | None:
        """The least worn set of this kind, which the car then no longer has. None if it has none."""
        mine = [s for s in self.left[c] if s.compound == compound]
        if not mine:
            return None
        best = min(mine, key=lambda s: s.wear)
        self.left[c].remove(best)
        return best

    def give_back(self, c: int, used: TyreSet, condition) -> None:
        """The set comes off the car with the wear that it has now."""
        s = condition.state
        worn = replace(used, front=float(s.wear_front[c]), rear=float(s.wear_rear[c]), laps=used.laps + float(s.tyre_laps[c]))
        if worn.wear < RUN_OUT:
            self.left[c].append(worn)

    def new(self, c: int, compound: int) -> int:
        return sum(s.compound == compound and s.wear == 0 for s in self.left[c])

    def counts(self, c: int) -> list[int]:
        """Sets per kind, in the order of condition_params: soft, medium, hard, intermediate, wet."""
        return [sum(s.compound == kind for s in self.left[c]) for kind in range(5)]

    def restrict(self, counts: dict[int, int]) -> None:
        """Sets go back to the supplier until no more than these are left; the most worn ones first."""
        for c, mine in enumerate(self.left):
            kept = []
            for kind in range(5):
                same = sorted((s for s in mine if s.compound == kind), key=lambda s: s.wear)
                kept += same[:counts.get(kind, len(same))]
            self.left[c] = kept
