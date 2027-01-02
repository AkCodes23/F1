"""Processes that each simulate some of the circuits.

What is loaded here is loaded once for every process. So the learning libraries stay out: they take half of the memory of a
process, and the drivers of an exam work without them (driver.py).
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import traceback
import types
from pathlib import Path

import numpy as np

from .evaluate import SELECTION_SEED

THREADS = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
PATIENCE_S = 10.0
SKILL_STARTS = 384      # of an exam during training: a success of 30% is then known to about 2 points


class Workers:
    """One process for each group of circuits. `ask` sends a method's name and its arguments to all and waits."""

    def __init__(self, make, groups: list[tuple]):
        """`make(*group)` builds in each process the object whose methods are called."""
        context, before = multiprocessing.get_context("spawn"), {name: os.environ.get(name) for name in THREADS}
        os.environ.update(dict.fromkeys(THREADS, "1"))  # read by a process when it starts
        main, sys.modules["__main__"] = sys.modules["__main__"], types.ModuleType("__main__")   # or each would load the trainer too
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
            sys.modules["__main__"] = main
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


class Part:
    """Some of the circuits of a SplitRacingVecEnv."""

    def __init__(self, first: int, tracks: list[str], circuits: int, each: int, car: str, seed: int, skills: tuple[str, ...], options: dict):
        from .racing import RacingFields

        seeds = np.random.SeedSequence(seed).spawn(circuits)[first:first + len(tracks)]
        self._env, self._teacher, self._exam = RacingFields(tracks, each * len(tracks), car, seeds, **options), None, None
        self._skills, self._drill = skills, None
        self._exam_of = dict(tracks=tracks, car=car, extras=options.get("extras", ()), first=first, circuits=circuits)

    def facts(self):
        return self._env.sizes

    def reset(self):
        return self._env.reset()

    def step(self, actions):
        obs, reward, done, infos = self._env.step(actions)
        return obs, reward, done, [infos[i] for i in np.flatnonzero(done)]

    def teach(self):
        self._teacher = self._teacher or self._env.teacher()
        return self._teacher()

    def lessons(self, on: bool) -> None:
        self._env.lessons(on)

    def grow(self, progress: float, crash_price: float | None = None) -> None:
        self._env.grow(progress, crash_price)

    def remember(self, path: str) -> None:
        from .driver import read_driver

        self._env.remember(read_driver(Path(path)))

    def starts(self) -> dict[str, dict[str, int]]:
        return self._env.starts()

    def measure(self, path: str | None, seed: int | None) -> dict:
        """`path`: None for the rule driver."""
        from .driver import read_driver
        from .exam import RaceExam

        self._exam = self._exam or RaceExam(**self._exam_of)
        act = read_driver(Path(path)) if path else None
        found = self._exam.measure(act) if seed is None else self._exam.race(act, seed)
        if self._skills:
            from .drills import DrillExam, share_of_goals

            self._drill = self._drill or DrillExam(**self._exam_of, seed=SELECTION_SEED, starts=SKILL_STARTS, drills=self._skills)
            marks = self._drill.measure(act, seed)
            found |= {name: mark["done"] for name, mark in marks.items()} | {f"{name}, contacts": mark["contacts"] for name, mark in marks.items()}
            found["skills"] = share_of_goals({name: mark["done"] for name, mark in marks.items()})
        return found
