"""The racing environment and its exam, spread over processes: each one has some of the circuits (workers.py).

A circuit has a simulation of its own, and a step of one costs almost the same for 4 cars as for 100, so many circuits are
only fast side by side. The split changes no number: every circuit keeps its own luck wherever it runs.
"""
from __future__ import annotations

import numpy as np

from .driver import plain
from .env import F1VecEnv
from .racing_env import spaces
from .workers import Part, Workers, split


class SplitRacingVecEnv(F1VecEnv):
    """A RacingVecEnv whose circuits run at the same time."""

    def __init__(self, tracks: list[str], n_envs: int, car: str, seed: int = 0, processes: int = 4, skills: tuple[str, ...] = (), **options):
        """`skills`: every exam also has these drills of drills.py."""
        if n_envs % len(tracks):
            raise ValueError(f"{n_envs} cars cannot be spread over {len(tracks)} circuits")
        each, parts = n_envs // len(tracks), split(tracks, processes)
        self._ends = np.cumsum([each * len(names) for _, names in parts])[:-1]
        self._shares = np.array([len(names) for _, names in parts]) / len(tracks)
        self._workers = Workers(Part, [(first, names, len(tracks), each, car, seed, skills, options) for first, names in parts])
        self.render_mode = None
        super(F1VecEnv, self).__init__(n_envs, *spaces(self._workers.made[0]))

    def reset(self):
        return np.concatenate(self._workers.ask("reset"))

    def step_async(self, actions):
        self._workers.send("step", [(a,) for a in np.split(np.asarray(actions), self._ends)])

    def step_wait(self):
        parts = self._workers.receive()
        obs, reward, done = (np.concatenate([part[k] for part in parts]) for k in range(3))
        infos = [{} for _ in range(self.num_envs)]
        for i, info in zip(np.flatnonzero(done), (info for part in parts for info in part[3])):
            infos[i] = info
        return obs, reward, done, infos

    def teacher(self):
        return lambda: np.concatenate(self._workers.ask("teach"))

    def lessons(self, on: bool) -> None:
        self._workers.ask("lessons", [(on,)] * len(self._workers.made))

    def grow(self, progress: float) -> None:
        self._workers.ask("grow", [(progress,)] * len(self._workers.made))

    def remember(self, path) -> None:
        """The model in this file drives some of the rivals from now on."""
        self._workers.ask("remember", [(plain(path),)] * len(self._workers.made))

    def measure_file(self, path, seed: int | None = None) -> dict:
        """What RaceExam.measure finds for a saved model, with the circuits side by side. `seed`: only the races, from other starts."""
        parts = self._workers.ask("measure", [(plain(path), seed)] * len(self._shares))
        found = {name: float(self._shares @ [part[name] for part in parts]) for name in parts[0] if name not in ("laps", "starts", "circuits")}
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
