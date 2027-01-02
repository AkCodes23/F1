"""The racing environment and its exam, spread over processes: each one has some of the circuits (workers.py).

A circuit has a simulation of its own, and a step of one costs almost the same for 4 cars as for 100, so many circuits are
only fast side by side. The split changes no number: every circuit keeps its own luck wherever it runs.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.params import CARS

from .driver import plain
from .drills import share_of_goals
from .env import F1VecEnv
from .mirror import Mirror, landmarks
from .racing_env import spaces
from .workers import Part, Workers, split


class SplitRacingVecEnv(F1VecEnv):
    """A RacingVecEnv whose circuits run at the same time."""

    def __init__(self, tracks: list[str], n_envs: int, car: str, seed: int = 0, processes: int = 4, skills: tuple[str, ...] = (), mirror: bool = False, blind: bool = False, **options):
        """`skills`: every exam also has these drills of drills.py. `mirror`: every second car lives in the mirror image of its circuit
        (mirror.py). Only the learner is told so; races, rivals and exams are those of the real circuits. `blind`: two of every four cars do not see
        hills, banking and kerbs, so that nobody learns to know a circuit by them instead of by its road."""
        if n_envs % len(tracks):
            raise ValueError(f"{n_envs} cars cannot be spread over {len(tracks)} circuits")
        each, parts = n_envs // len(tracks), split(tracks, processes)
        self._ends = np.cumsum([each * len(names) for _, names in parts])[:-1]
        self._shares = np.array([len(names) for _, names in parts]) / len(tracks)
        self._skills = skills
        self._workers = Workers(Part, [(first, names, len(tracks), each, car, seed, skills, options) for first, names in parts])
        self.render_mode = None
        super(F1VecEnv, self).__init__(n_envs, *spaces(self._workers.made[0]))
        self._mirror = Mirror(CARS[car], options.get("extras", ())) if mirror else None
        self._blind = np.ix_(np.flatnonzero(np.arange(n_envs) % 4 >= 2), landmarks(options.get("extras", ()))) if blind else None

    def _turned(self, rows: np.ndarray, how: str) -> np.ndarray:
        """What the cars see (`seen`) or do (`done`), with left and right changed over for those in the mirror."""
        if self._mirror is not None:
            rows = np.array(rows)
            rows[1::2] = getattr(self._mirror, how)(rows[1::2])
        if self._blind is not None and how == "seen":
            rows = np.array(rows)
            rows[self._blind] = 0.0
        return rows

    def reset(self):
        return self._turned(np.concatenate(self._workers.ask("reset")), "seen")

    def step_async(self, actions):
        self._workers.send("step", [(a,) for a in np.split(self._turned(np.asarray(actions), "done"), self._ends)])

    def step_wait(self):
        parts = self._workers.receive()
        obs, reward, done = (np.concatenate([part[k] for part in parts]) for k in range(3))
        infos = [{} for _ in range(self.num_envs)]
        for i, info in zip(np.flatnonzero(done), (info for part in parts for info in part[3])):
            infos[i] = info
            if self._mirror and i % 2:
                info["terminal_observation"] = self._mirror.seen(info["terminal_observation"])
            if self._blind is not None and i % 4 >= 2:
                info["terminal_observation"][self._blind[1].ravel()] = 0.0
        return self._turned(obs, "seen"), reward, done, infos

    def teacher(self):
        return lambda: self._turned(np.concatenate(self._workers.ask("teach")), "done")

    def lessons(self, on: bool) -> None:
        self._workers.ask("lessons", [(on,)] * len(self._workers.made))

    def grow(self, progress: float, crash_price: float | None = None) -> None:
        self._workers.ask("grow", [(progress, crash_price)] * len(self._workers.made))

    def remember(self, path) -> None:
        """The model in this file drives some of the rivals from now on."""
        self._workers.ask("remember", [(plain(path),)] * len(self._workers.made))

    def measure_file(self, path, seed: int | None = None) -> dict:
        """What RaceExam.measure finds for a saved model, with the circuits side by side. `seed`: only the races, from other starts."""
        parts = self._workers.ask("measure", [(plain(path), seed)] * len(self._shares))
        found = {name: float(self._shares @ [part[name] for part in parts]) for name in parts[0] if name not in ("laps", "starts", "circuits")}
        if self._skills:
            found["skills"] = share_of_goals({name: found[name] for name in self._skills})      # of all circuits together
        found["starts"] = sum(part["starts"] for part in parts)
        found["circuits"] = [row for part in parts for row in part["circuits"]]
        return found if seed is not None else {**found, "laps": [lap for part in parts for lap in part["laps"]]}

    def starts(self) -> dict[str, dict[str, int]]:
        """How many runs of each kind of start (tales.py) have ended since the last call, and how many of them in a crash."""
        parts = self._workers.ask("starts")
        names = max(parts, key=len)              # a part without full grids knows fewer kinds
        return {name: {what: sum(part[name][what] for part in parts if name in part) for what in ("ended", "lost")} for name in names}

    def close(self) -> None:
        self._workers.close()
