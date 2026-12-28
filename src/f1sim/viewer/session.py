"""What happens while driving or watching. No graphics here, so it can be tested headless."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from f1sim.rl.store import is_finished, newest_model
from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.limits import lost
from f1sim.sim.telemetry import Telemetry
from f1sim.track.road import circuits

STEER_ON, STEER_OFF = 3.0, 5.0   # per second: how fast held keys wind the wheel on and release it
RESTART_PAUSE_S = 3.0
RECENT_S = 600                   # a run whose log changed this recently counts as live
KEEP_SAMPLES = 2600              # 130 s stay in memory, enough to show the previous lap; a log folder gets all of it
MAX_CATCH_UP_S = 0.25            # after a stall, skip time instead of fast-forwarding
REACHED_OVER_S = 1.0             # smoothing of the displayed playback speed
WATCH_LAPS = 2                   # a round ends when a car has done a standing and a flying lap


def asked_by(keys: set[str]) -> tuple[int, float]:
    """(steering, + to the left; pedal, + throttle) that these keys ask for in full. With both pedals down the brakes win: a finger that is
    still on the throttle must not take them away."""
    return ("left" in keys) - ("right" in keys), -1.0 if "brake" in keys else float("throttle" in keys)


class KeyboardControl:
    """Turns on/off keys into smooth steering."""

    def __init__(self, steer: float = 0.0):
        self.steer = float(steer)

    def update(self, keys: set[str], dt: float) -> tuple[float, float]:
        want, pedal = asked_by(keys)
        rate = (STEER_ON if want and want * self.steer >= 0 else STEER_OFF) * dt
        self.steer += float(np.clip(want - self.steer, -rate, rate))
        return self.steer, pedal


class Playback:
    """How many simulation steps each drawn frame owes, at a chosen speed."""

    RATES = (0.25, 0.5, 1, 2, 4, 8, 16)

    def __init__(self, sim_dt: float):
        self.sim_dt, self.owed, self._at = sim_dt, 0.0, self.RATES.index(1)
        self.reached = 1.0  # speed really achieved, smoothed

    @property
    def rate(self) -> float:
        return self.RATES[self._at]

    @property
    def blend(self) -> float:
        """How far the picture is between the last two simulated steps."""
        return min(self.owed / self.sim_dt, 1.0)

    def faster(self) -> None:
        self._at = min(self._at + 1, len(self.RATES) - 1)

    def slower(self) -> None:
        self._at = max(self._at - 1, 0)

    def real_time(self) -> None:
        self._at = self.RATES.index(1)

    def due(self, dt: float) -> int:
        """Steps to simulate for a frame that took dt. After a stall, time is skipped instead of made up."""
        self.owed += min(dt, MAX_CATCH_UP_S) * self.rate
        steps = int(self.owed / self.sim_dt + 1e-9)
        self.owed -= steps * self.sim_dt
        return steps

    def done(self, steps: int, dt: float) -> None:
        share = min(dt / REACHED_OVER_S, 1.0)
        self.reached += share * (steps * self.sim_dt / max(dt, 1e-6) - self.reached)


class Session:
    """What the three kinds share: cars on one circuit, which can be changed."""

    labels: list[str]
    log: Path | None = None
    setup: dict | None = None

    drive_on = False  # True: a car that leaves the road is slowed by the grass instead of stopped

    def _open(self, track: str, n_cars: int, car, names=None) -> None:
        self.sim = BatchSim([track], n_cars, car, wearing=self.setup is not None)
        for c in range(n_cars if self.setup is not None else 0):
            self.sim.fit(c, **self.setup)
        self._names = names or self.labels
        self.sim.free_drive = self.drive_on and self.sim.car.dynamic
        self.telemetry = Telemetry(self.sim, KEEP_SAMPLES, self.log, self._names)

    def change_track(self, track: str) -> None:
        """Start again on another circuit with the same car and drivers. An unknown one changes nothing."""
        car, old = self._same_car(), self.telemetry
        if track not in circuits(self.sim.car):
            raise KeyError(f"this car has no circuit {track!r}")
        old.close()
        self._new_log(track)
        self._open(track, self.sim.n_cars, car, self._names)
        self.restart()

    def _same_car(self):
        """What `_open` is given on another circuit."""
        return self.sim.car

    def _new_log(self, name: str) -> None:
        if self.log:
            self._moves = getattr(self, "_moves", 0) + 1
            self.log = (self.log.parent if self._moves > 1 else self.log) / f"{self._moves}_{name}"

    def restart(self) -> None:
        raise NotImplementedError


class HumanSession(Session):
    """One car on keys. `rivals` are (label, act) drivers starting from the line at the same time.

    `setup` (fuel, compound: see BatchSim.fit) makes tyres, brakes, fuel and battery count, for every car.
    """

    drive_on = True

    def __init__(self, track: str, car="f1", rivals=(), log: Path | None = None,
                 setup: dict | None = None):
        self.rivals = list(rivals)
        self.labels = ["You"] + [label for label, _ in self.rivals]
        self.log, self.setup = log, setup
        self._open(track, 1 + len(self.rivals), car)
        self.restart()

    def restart(self) -> None:
        self.keys = KeyboardControl()
        self.resets = 0
        for c in range(self.sim.n_cars):
            self.sim.place(c, s=0.0)

    @property
    def best_lap(self) -> float | None:
        return self.telemetry.best_lap(0)

    def step(self, keys: set[str]) -> None:
        sim = self.sim
        actions = np.zeros((sim.n_cars, 2))
        actions[0] = self.keys.update(keys, sim.dt)
        _rival_actions(sim, self.rivals, actions, first=1)
        sim.step(actions)
        self.telemetry.record()
        if sim.off[0]:
            self.telemetry.void_lap(0)
        if lost(sim)[0]:  # back to the centreline where you left it
            self.resets += 1
            self.keys = KeyboardControl()
            sim.place(0, s=sim.s[0])


class WatchSession(Session):
    """Several trained drivers start together; the round restarts when it is decided."""

    def __init__(self, track: str, drivers, car="f1", log: Path | None = None):
        self.drivers = list(drivers)
        self.labels = [label for label, _ in self.drivers]
        self.log = log
        self._open(track, len(self.drivers), car)
        self.round, self._pause = 1, 0.0
        self.restart()

    def restart(self) -> None:
        self._pause = 0.0
        for c in range(self.sim.n_cars):
            self.sim.place(c, s=0.0)

    def _describe(self, c: int) -> None:
        """Name, training so far, and whether the circuit is new to it: then crashing is no surprise."""
        if self._loaded[c]:
            known = self.sim.names[0] in self._trained_on[c]
            self.labels[c] = f"{self.runs[c].name}, {_steps_label(self._loaded[c][1])}{'' if known else ', never trained here'}"

    def step(self) -> None:
        sim = self.sim
        actions = np.zeros((sim.n_cars, 2))
        _rival_actions(sim, self.drivers, actions, first=0)
        sim.step(actions)
        self.telemetry.record()
        stuck = (sim.v < 0.5) & (sim.t > 10)
        if (sim.off | stuck).all() or (sim.laps >= WATCH_LAPS).any():
            self._pause += sim.dt
            if self._pause >= RESTART_PAUSE_S:
                self.round += 1
                self.restart()


class LiveSession(Session):
    """One car per training run, always driven by that run's newest checkpoint.

    Only reads the files training writes, so it cannot disturb a run. Cars restart one by one. The last car
    is the expert, which shows how the circuit can be driven, also where no run has trained.
    """

    def __init__(self, track: str, runs: list[Path], load, car="f1", log: Path | None = None):
        self._load, self.log = load, log
        self._seen: set[Path] = set()
        self._take(track, runs, car)

    def _take(self, track: str, runs: list[Path], car) -> None:
        self.runs = [Path(r) for r in runs]
        self.labels = [f"{r.name} (waiting)" for r in self.runs] + ["expert"]
        self._trained_on = [set(_config(r).get("tracks", ())) for r in self.runs]
        self._open(track, len(self.labels), car, [r.name for r in self.runs] + ["expert"])
        self.curves: list[list[dict]] = [[] for _ in self.runs]
        self.crashes = np.zeros(len(self.labels), dtype=int)
        self._drivers = [("", _parked)] * len(self.runs) + [("", ExpertDriver)]
        self._loaded: list = [None] * len(self.runs)
        self.restart()

    def restart(self) -> None:
        self._wait = np.zeros(len(self.labels))
        for c in range(self.sim.n_cars):
            self.sim.place(c, s=0.0)

    def new_round(self, root: Path) -> list[Path]:
        """The runs training now, if there are some that are not shown yet and no more are just starting."""
        now = set(training_now(root))
        settled, self._seen = now == self._seen, now
        return sorted(now) if settled and now - set(self.runs) else []

    def show(self, runs: list[Path]) -> None:
        """Replace the cars by those of other runs, on the same circuit. Only runs with one kind of car."""
        runs, car = same_car(runs)
        self.telemetry.close()
        self._new_log(runs[0].name)
        self._take(self.sim.names[0], runs, car)

    def refresh(self) -> None:
        """Swap in any newer checkpoint and reread the learning curves."""
        for c, run in enumerate(self.runs):
            self.curves[c] = read_progress(run)
            self._describe(c)
            newest = newest_model(run)
            steps = self.curves[c][-1].get("steps", 0) if self.curves[c] else 0
            version = newest and (newest.stat().st_mtime_ns, steps)
            if newest is None or version == self._loaded[c]:
                continue
            try:
                act = self._load(newest)
            except Exception:  # still being written by the trainer; the next refresh gets it
                continue
            self._loaded[c], self._drivers[c] = version, ("", act)
            self._describe(c)
            self.telemetry.forget_laps(c)  # they were driven by the previous version

    def _describe(self, c: int) -> None:
        """Name, training so far, and whether the circuit is new to it: then crashing is no surprise."""
        if self._loaded[c]:
            known = self.sim.names[0] in self._trained_on[c]
            self.labels[c] = f"{self.runs[c].name}, {_steps_label(self._loaded[c][1])}{'' if known else ', never trained here'}"

    def step(self) -> None:
        sim = self.sim
        actions = np.zeros((sim.n_cars, 2))
        _rival_actions(sim, self._drivers, actions, first=0)
        sim.step(actions)
        self.telemetry.record()
        for c in range(sim.n_cars):
            if not sim.off[c] and not (sim.v[c] < 0.5 and sim.t[c] > 10):
                continue
            self._wait[c] += sim.dt
            if self._wait[c] >= RESTART_PAUSE_S:
                self.crashes[c] += bool(sim.off[c])
                self._wait[c] = 0.0
                sim.place(c, s=0.0)


def _parked(obs):
    return np.zeros((len(obs), 2))


def read_progress(run: Path) -> list[dict]:
    """Evaluations so far. A last line that is still being written is skipped."""
    log = Path(run) / "progress.jsonl"
    rows = []
    for line in log.read_text().splitlines() if log.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


def training_now(root: Path) -> list[Path]:
    logs = {p.parent: p.stat().st_mtime for p in Path(root).glob("*/progress.jsonl")}
    return sorted(r for r, changed in logs.items() if changed > time.time() - RECENT_S and not is_finished(r))


def active_runs(root: Path) -> list[Path]:
    """Runs being trained now, or the most recent one if none is."""
    logs = [p for p in Path(root).glob("*/progress.jsonl") if newest_model(p.parent)]
    if not training_now(root) and not logs:
        raise FileNotFoundError(f"no training runs in {root}; start one with f1sim-train")
    return training_now(root) or [max(logs, key=lambda p: p.stat().st_mtime).parent]


def _config(run: Path) -> dict:
    path = Path(run) / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def same_car(runs: list[Path]) -> tuple[list[Path], str]:
    """The runs that drive the same car as the first one, and that car."""
    cars = [_config(run)["car"] for run in runs]
    return [run for run, car in zip(runs, cars) if car == cars[0]], cars[0]


def _rival_actions(sim, drivers, actions, first: int) -> None:
    """A driver is a function of what its car sees, or ExpertDriver, which looks at the simulation itself."""
    if drivers:
        obs = sim.observe()
        for i, (_, act) in enumerate(drivers, start=first):
            actions[i] = _expert(sim).act()[i] if act is ExpertDriver else act(obs[i: i + 1])[0]


@lru_cache(maxsize=1)
def _expert(sim) -> ExpertDriver:
    return ExpertDriver(sim)


def pick_checkpoints(run: Path, count: int) -> list[tuple[str, Path]]:
    """`count` checkpoints from early to best, spaced evenly in log(steps) to show the learning."""
    steps = {int(re.search(r"\d+", p.stem).group()): p for p in Path(run).glob("step_*.zip")}
    trained = sorted(s for s in steps if s >= 1000)
    best = Path(run) / "best.zip"
    if not best.exists():
        raise FileNotFoundError(f"{run} has no saved models; train first with f1sim-train")
    if not trained:  # newer runs keep two versions
        return [("Latest", newest_model(run)), ("Best", best)]
    targets = np.geomspace(trained[0], trained[-1], count)[:-1]
    chosen = sorted({min(trained, key=lambda s: abs(np.log(s / t))) for t in targets})
    return [(_steps_label(s), steps[s]) for s in chosen] + [("Best", best)]


def _steps_label(steps: int) -> str:
    return f"{steps / 1e6:.1f}M steps" if steps >= 1e6 else f"{steps / 1e3:.0f}k steps"
