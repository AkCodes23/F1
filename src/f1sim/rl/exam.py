"""How good a racing driver is: laps alone on each circuit, and a minute of racing against itself and the rules.

The same starts every time, so that versions and algorithms can be compared. `seed` sets them; the figures in a report use
another one than the choice of the best version during training.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED
from f1sim.track.road import reference_lap

from .evaluate import RACE_SELECTION_STARTS, SELECTION_SEED, TIME_LIMIT_S
from .racing import RACERS, RacingEpisodes

LAP_FUEL_KG, LAP_TYRE = 10.0, "medium"
RACE_S = 60.0
BESIDE_M = (0.0, -1.5, 1.5, 0.75)   # laps alone, side by side: one from each of these places, as one lap may be luck


def answers(act, fields: list[RacingEpisodes], cars: list[np.ndarray]) -> list[np.ndarray]:
    """What `act` does with these cars of every field, all asked at once; without one, what the rules do."""
    if act is None:
        return [field.by_rules(some) for field, some in zip(fields, cars)]
    return np.split(act(np.concatenate([field.observe(some) for field, some in zip(fields, cars)])), np.cumsum([len(c) for c in cars])[:-1])


class RaceExam:
    """`measure(act)` gives what a training log keeps of one version. The simulations are built once and used again."""

    def __init__(self, tracks: list[str], car: str = CORRECTED, seed: int = SELECTION_SEED, cars: int = RACE_SELECTION_STARTS,
                 extras: tuple[str, ...] = (), first: int = 0, circuits: int | None = None):
        """`first`, `circuits`: the place of these circuits in an exam of so many, of which this is a part (split.py)."""
        self.tracks, self.car, self.seed, self._first = list(tracks), car, seed, first
        learners = RACERS - 1
        races = max(round(cars / (circuits or len(tracks)) / learners), 1)
        fresh = lambda: np.random.default_rng(seed)
        self._steps = int(RACE_S / 0.05)
        self._alone = [RacingEpisodes(t, len(BESIDE_M), fresh(), car, 10**9, racers=1, rivals=0, extras=extras) for t in tracks]
        self._fields = [RacingEpisodes(t, races * RACERS, fresh(), car, 10**9, extras=extras) for t in tracks]

    def measure(self, act=None) -> dict:
        """`act(observations)`; None for the rule driver."""
        return {**self.race(act), "laps": self.laps(act)}

    def laps(self, act) -> list[dict]:
        """A standing and a flying lap on every circuit, alone on new tyres with little fuel, by a few cars at once."""
        tries = np.arange(len(BESIDE_M))
        for field in self._alone:
            for c, beside in enumerate(BESIDE_M):
                field.sim.fit(c, fuel=LAP_FUEL_KG, compound=LAP_TYRE)
                field.sim.place(c, 0.0, beside)
            field.forget()
            field.cockpit.usual(tries)
        shape = (len(self._alone), len(tries))
        standing, flying, driven, out = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape), np.zeros(shape, dtype=bool)
        while True:
            on = [~out[k] & np.isnan(flying[k]) for k in range(len(self._alone))]
            running = [k for k, field in enumerate(self._alone) if on[k].any() and field.sim.t[0] < TIME_LIMIT_S]
            if not running:
                break
            actions = answers(act, [self._alone[k] for k in running], [tries] * len(running))
            for k, action in zip(running, actions):
                field, sim = self._alone[k], self._alone[k].sim
                out[k] |= field.step(action)[1] & on[k]
                standing[k] = np.where((sim.laps == 1) & np.isnan(standing[k]) & on[k], sim.last_lap, standing[k])
                flying[k] = np.where((sim.laps >= 2) & on[k] & ~out[k], sim.last_lap, flying[k])
                driven[k] = np.where(on[k], sim.travelled / sim.tracks[0].length, driven[k])
        return [self._lap(k, standing[k], flying[k], driven[k]) for k in range(len(self._alone))]

    def _lap(self, k: int, standing: np.ndarray, flying: np.ndarray, driven: np.ndarray) -> dict:
        """`clean`: every car got round twice. `clean_share`: how many did."""
        mean = lambda times: None if np.isnan(times).all() else float(np.nanmean(times))
        share = float(np.mean(~np.isnan(flying)))
        return {"track": self.tracks[k], "clean": share == 1.0, "clean_share": share, "standing_s": mean(standing), "flying_s": mean(flying),
                "distance_laps": float(driven.min()), "reference_s": reference_lap(self.tracks[k], CARS[self.car])}

    def race(self, act, seed: int | None = None) -> dict:
        """Share of cars that go out within a minute, and passes and contacts for each car and minute. `seed`: for other starts."""
        seed = self.seed if seed is None else seed
        for k, field in enumerate(self._fields):
            field.reseed(np.random.default_rng([seed, self._first + k]))
            field.forget()
            field.begin()
        mine = [f.mine for f in self._fields]
        failed = [np.zeros(len(m), dtype=bool) for m in mine]
        for _ in range(self._steps):
            actions = answers(act, self._fields, mine)
            for k, field in enumerate(self._fields):
                terminated = field.step(actions[k])[1]
                failed[k] |= terminated[mine[k]]
                for c in np.flatnonzero(terminated):
                    field.spawn(c)
        per_car = lambda name: float(np.concatenate([getattr(f, name)[m] for f, m in zip(self._fields, mine)]).mean())
        return {"crash_rate": float(np.concatenate(failed).mean()), "passes": per_car("passes"), "contacts": per_car("hits"),
                "starts": sum(map(len, mine))}
