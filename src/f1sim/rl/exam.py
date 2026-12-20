"""How good a racing driver is: laps alone on each circuit, and a minute of racing against itself and the rules.

The same starts every time, so that versions and algorithms can be compared. `seed` sets them; the figures in a report use
another one than the choice of the best version during training.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED
from f1sim.track.road import reference_lap

from .evaluate import SELECTION_CARS, SELECTION_SEED, TIME_LIMIT_S
from .racing import RACERS, RacingEpisodes

LAP_FUEL_KG, LAP_TYRE = 10.0, "medium"
RACE_S = 60.0


class RaceExam:
    """`measure(act)` gives what a training log keeps of one version. The simulations are built once and used again."""

    def __init__(self, tracks: list[str], car: str = CORRECTED, seed: int = SELECTION_SEED, cars: int = SELECTION_CARS,
                 extras: tuple[str, ...] = (), first: int = 0, circuits: int | None = None):
        """`first`, `circuits`: the place of these circuits in an exam of so many, of which this is a part (split.py)."""
        self.tracks, self.car, self.seed, self._first = list(tracks), car, seed, first
        learners = RACERS - 1
        races = max(round(cars / (circuits or len(tracks)) / learners), 1)
        fresh = lambda: np.random.default_rng(seed)
        self._steps = int(RACE_S / 0.05)
        self._alone = [RacingEpisodes(t, 1, fresh(), car, 10**9, racers=1, rivals=0, extras=extras) for t in tracks]
        self._fields = [RacingEpisodes(t, races * RACERS, fresh(), car, 10**9, extras=extras) for t in tracks]

    def measure(self, act) -> dict:
        return {**self.race(act), "laps": self.laps(act)}

    def laps(self, act) -> list[dict]:
        """A standing and a flying lap on every circuit, alone on new tyres with little fuel."""
        for field in self._alone:
            field.sim.fit(0, fuel=LAP_FUEL_KG, compound=LAP_TYRE)
            field.sim.place(0, 0.0)
            field.forget()
            field.cockpit.usual(np.array([0]))
        standing, out = np.full(len(self._alone), np.nan), np.zeros(len(self._alone), dtype=bool)
        while True:
            running = [k for k, f in enumerate(self._alone) if not out[k] and f.sim.laps[0] < 2 and f.sim.t[0] < TIME_LIMIT_S]
            if not running:
                break
            actions = act(np.concatenate([self._alone[k].observe() for k in running]))
            for k, action in zip(running, actions):
                field = self._alone[k]
                out[k] = field.step(action[None])[1][0]
                if field.sim.laps[0] == 1 and np.isnan(standing[k]):
                    standing[k] = field.sim.last_lap[0]
        return [self._lap(k, field, standing[k], out[k]) for k, field in enumerate(self._alone)]

    def _lap(self, k: int, field: RacingEpisodes, standing: float, out: bool) -> dict:
        sim, clean = field.sim, bool(field.sim.laps[0] >= 2 and not out)
        return {"track": self.tracks[k], "clean": clean, "standing_s": None if np.isnan(standing) else float(standing),
                "flying_s": float(sim.last_lap[0]) if clean else None, "distance_laps": float(sim.travelled[0] / sim.tracks[0].length),
                "reference_s": reference_lap(self.tracks[k], CARS[self.car])}

    def race(self, act) -> dict:
        """Share of cars that go out within a minute, and passes and contacts for each car and minute."""
        for k, field in enumerate(self._fields):
            field.reseed(np.random.default_rng([self.seed, self._first + k]))
            field.forget()
            field.begin()
        mine = [f.mine for f in self._fields]
        ends = np.cumsum([len(m) for m in mine])[:-1]
        failed = [np.zeros(len(m), dtype=bool) for m in mine]
        for _ in range(self._steps):
            actions = np.split(act(np.concatenate([f.observe(m) for f, m in zip(self._fields, mine)])), ends)
            for k, field in enumerate(self._fields):
                terminated = field.step(actions[k])[1]
                failed[k] |= terminated[mine[k]]
                for c in np.flatnonzero(terminated):
                    field.spawn(c)
        per_car = lambda name: float(np.concatenate([getattr(f, name)[m] for f, m in zip(self._fields, mine)]).mean())
        return {"crash_rate": float(np.concatenate(failed).mean()), "passes": per_car("passes"), "contacts": per_car("hits")}
