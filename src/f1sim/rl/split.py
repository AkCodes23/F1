"""The racing environment and its exam, spread over processes: each one has some of the circuits.

A circuit has a simulation of its own, and a step of one costs almost the same for 4 cars as for 100, so many circuits are
only fast side by side. The split changes no number: every circuit keeps its own luck wherever it runs.
"""
from __future__ import annotations

import multiprocessing
import os
import traceback
from pathlib import Path

import gymnasium as gym
import numpy as np

from .env import F1VecEnv

THREADS = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
PATIENCE_S = 10.0


class Workers:
    """One process for each group of circuits. `ask` sends a method's name and its arguments to all and waits."""

    def __init__(self, make, groups: list[tuple]):
        """`make(*group)` builds in each process the object whose methods are called."""
        context, before = multiprocessing.get_context("spawn"), {name: os.environ.get(name) for name in THREADS}
        os.environ.update(dict.fromkeys(THREADS, "1"))  # read by a process when it starts
        self._lines, self._processes = [], []
        try:
            for group in groups:
                mine, its = context.Pipe()
                process = context.Process(target=_serve, args=(its, make, group), daemon=True)
                process.start()
                its.close()
                self._lines.append(mine)
                self._processes.append(process)
        finally:
            for name, value in before.items():
                os.environ.pop(name) if value is None else os.environ.__setitem__(name, value)
        self.made = [self._answer(line) for line in self._lines]

    def ask(self, name: str, arguments: list[tuple] | None = None) -> list:
        self.send(name, arguments)
        return self.receive()

    def send(self, name: str, arguments: list[tuple] | None = None) -> None:
        """Starts the call in all processes without waiting, so the caller can work meanwhile; `receive` collects it."""
        for line, given in zip(self._lines, arguments or [()] * len(self._lines)):
            line.send((name, given))

    def receive(self) -> list:
        return [self._answer(line) for line in self._lines]

    @staticmethod
    def _answer(line):
        good, value = line.recv()
        if not good:
            raise RuntimeError(f"in a process of the environment:\n{value}")
        return value

    def close(self) -> None:
        for line in self._lines:
            line.close()     # which ends the process
        for process in self._processes:
            process.join(PATIENCE_S)
            if process.is_alive():
                process.terminate()
        self._lines, self._processes = [], []


def _serve(line, make, group) -> None:
    try:
        import torch
        torch.set_num_threads(1)
        made = make(*group)
        line.send((True, made.facts()))
        while True:
            name, given = line.recv()
            line.send((True, getattr(made, name)(*given)))
    except (EOFError, BrokenPipeError, ConnectionResetError, KeyboardInterrupt):
        pass  # the learner is done
    except Exception:
        line.send((False, traceback.format_exc()))


def split(tracks: list[str], processes: int) -> list[tuple[int, list[str]]]:
    """(index of the first one, circuits) for each process, in order and as even as possible."""
    cuts = np.linspace(0, len(tracks), min(processes, len(tracks)) + 1).round().astype(int)
    return [(int(a), list(tracks[a:b])) for a, b in zip(cuts, cuts[1:])]


class _Part:
    """Some of the circuits of a RacingVecEnv."""

    def __init__(self, first: int, tracks: list[str], circuits: int, each: int, car: str, seed: int, options: dict):
        from .racing import RacingVecEnv

        seeds = np.random.SeedSequence(seed).spawn(circuits)[first:first + len(tracks)]
        self._env, self._teacher, self._exam = RacingVecEnv(tracks, each * len(tracks), car, seeds, **options), None, None
        self._exam_of = dict(tracks=tracks, car=car, extras=options.get("extras", ()), first=first, circuits=circuits)

    def facts(self):
        return self._env.observation_space.shape, self._env.action_space.shape

    def reset(self):
        return self._env.reset()

    def step(self, actions):
        obs, reward, done, infos = self._env.step(actions)
        return obs, reward, done, [infos[i] for i in np.flatnonzero(done)]

    def teach(self):
        self._teacher = self._teacher or self._env.teacher()
        return self._teacher()

    def grow(self, progress: float) -> None:
        self._env.grow(progress)

    def remember(self, path: str) -> None:
        from .evaluate import load_policy

        self._env.remember(load_policy(Path(path)))

    def measure(self, path: str, seed: int | None) -> dict:
        from .evaluate import load_policy
        from .exam import RaceExam

        self._exam = self._exam or RaceExam(**self._exam_of)
        act = load_policy(Path(path))
        return self._exam.measure(act) if seed is None else self._exam.race(act, seed)


class SplitRacingVecEnv(F1VecEnv):
    """A RacingVecEnv whose circuits run at the same time."""

    def __init__(self, tracks: list[str], n_envs: int, car: str, seed: int = 0, processes: int = 4, **options):
        if n_envs % len(tracks):
            raise ValueError(f"{n_envs} cars cannot be spread over {len(tracks)} circuits")
        each, parts = n_envs // len(tracks), split(tracks, processes)
        self._ends = np.cumsum([each * len(names) for _, names in parts])[:-1]
        self._shares = np.array([len(names) for _, names in parts]) / len(tracks)
        self._workers = Workers(_Part, [(first, names, len(tracks), each, car, seed, options) for first, names in parts])
        seen, acts = self._workers.made[0]
        self.render_mode = None
        super(F1VecEnv, self).__init__(n_envs, gym.spaces.Box(-5.0, 5.0, seen, np.float32), gym.spaces.Box(-1.0, 1.0, acts, np.float32))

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

    def grow(self, progress: float) -> None:
        self._workers.ask("grow", [(progress,)] * len(self._workers.made))

    def remember(self, path) -> None:
        """The model in this file drives some of the rivals from now on."""
        self._workers.ask("remember", [(str(path),)] * len(self._workers.made))

    def measure_file(self, path, seed: int | None = None) -> dict:
        """What RaceExam.measure finds for a saved model, with the circuits side by side. `seed`: only the races, from other starts."""
        parts = self._workers.ask("measure", [(str(path), seed)] * len(self._shares))
        found = {name: float(self._shares @ [part[name] for part in parts]) for name in parts[0] if name not in ("laps", "starts")}
        found["starts"] = sum(part["starts"] for part in parts)
        return found if seed is not None else {**found, "laps": [lap for part in parts for lap in part["laps"]]}

    def close(self) -> None:
        self._workers.close()
