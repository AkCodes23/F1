"""Where the time of a training goes, on this computer: a few seconds of every algorithm, nothing is kept.

    python -m f1sim.rl.speed                                            the four algorithms of the plan, as they would train
    python -m f1sim.rl.speed --algos ppo --device cpu cuda --processes 4 6
    python -m f1sim.rl.speed --course                                   as the course trains: its circuits and all that a driver is told
    python -m f1sim.rl.speed --algos fasttd3 --plain                    without the quicker arithmetic of the graphics card

"simulate" is the time the learner waits for the circuits, which drive by themselves while FastTD3 and FlashSAC learn.
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback

from f1sim.race.cockpit import SEEN

from .algorithms import ALGORITHMS, build
from .racing import RACERS
from .split import SplitRacingVecEnv
from .tune import RACING_CIRCUITS, RACING_MANY_CIRCUITS

WARM_STEPS = 40     # of every car, before the clock starts


class _Clock:
    """Counts the time spent in named methods, and stops a training after some seconds."""

    progress = 0.5

    def __init__(self, seconds: float, on_gpu: bool):
        self.spent, self._seconds, self._on_gpu = defaultdict(float), seconds, on_gpu
        self._began = self._from = None
        self.steps = 0
        self.ready = lambda: True

    def watch(self, thing, method: str, name: str) -> None:
        work = getattr(thing, method)

        def timed(*args, **kwargs):
            began = time.perf_counter()
            try:
                return work(*args, **kwargs)
            finally:
                if self._on_gpu:
                    torch.cuda.synchronize()     # or its work would count for whoever waits for it later
                self.spent[name] += time.perf_counter() - began
        setattr(thing, method, timed)

    def __call__(self, _model, steps: int) -> bool:
        if self._began is None:
            if steps >= self._from_steps and self.ready():
                self.spent.clear()
                self._began, self._from = time.perf_counter(), steps
            return True
        self.steps, self.elapsed = steps - self._from, time.perf_counter() - self._began
        return self.elapsed < self._seconds

    def start_after(self, steps: int) -> None:
        self._from_steps = steps


class _Ask(BaseCallback):
    def __init__(self, clock: _Clock):
        super().__init__()
        self._clock = clock

    def _on_step(self) -> bool:
        return self._clock(self.model, self.num_timesteps)


def measure(algo: str, tracks: list[str], car: str, device: str, processes: int, cars: int | None = None, seconds: float = 15.0,
            plain: bool = False, half: bool | None = None, upgraded: bool = True, recorded: bool = True, extras: tuple[str, ...] = ()) -> dict:
    """Gigabytes of the graphics card that it took (`gb`), milliseconds for each simulation step, by what they went to, and steps of cars a second."""
    torch.set_float32_matmul_precision("highest" if plain else "high")
    each_race = len(tracks) * (RACERS - 1)
    cars = (cars or ALGORITHMS[algo][0]) // each_race * each_race
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    env = SplitRacingVecEnv(tracks, cars, car, 0, processes, extras=extras)
    try:
        model = build(algo, env, 0, float, device, upgraded=upgraded)
        clock = _Clock(seconds, device == "cuda")
        clock.start_after(WARM_STEPS * cars)
        clock.watch(env, "step_wait", "simulate")
        if hasattr(model, "explore"):
            from .parallel import train
            model.settings = replace(model.settings, half=model.settings.half and not plain if half is None else half) if device == "cuda" else model.settings
            model.settings = replace(model.settings, recorded=model.settings.recorded and recorded)
            for method, name in (("explore", "drive"), ("learn", "learn"), ("observe", "remember")):
                clock.watch(model, method, name)
            train(model, env, clock)
        else:
            if hasattr(model, "recorded"):
                model.recorded = model.recorded and recorded
            if hasattr(model, "taught"):
                model.taught = True
            clock.watch(model, "train", "learn")
            clock.watch(model.policy, "forward", "drive")
            clock.ready = lambda: model._n_updates > 0
            model.learn(10**12, callback=_Ask(clock))
    finally:
        env.close()
    each = 1e3 * cars / clock.steps
    return {"steps_per_s": clock.steps / clock.elapsed, "gb": torch.cuda.max_memory_reserved() / 1e9 if device == "cuda" else 0.0, "cars": cars, "ms_per_step": clock.elapsed * each,
            **{name: spent * each for name, spent in clock.spent.items()}}


def recording_check(algo: str, device: str) -> tuple[float, float]:
    """(mean distance between the weights after recorded and after plain learning steps, mean distance that learning moved them).

    Both start alike and learn from the same experience with the same random numbers."""
    import numpy as np

    from .env import F1VecEnv

    cars, ends, updates = 64, [], 12
    for recorded in (False, True):
        torch.manual_seed(0)
        env, rng = F1VecEnv(["Spielberg"], cars, seed=0), np.random.default_rng(0)
        seen, acts = env.observation_space.shape[0], env.action_space.shape[0]
        model = build(algo, env, 0, float, device, upgraded=True)
        draw = lambda *size: rng.normal(size=size).astype(np.float32)
        if hasattr(model, "explore"):
            model.settings = replace(model.settings, recorded=recorded, batch=256, buffer_steps=100, warmup_steps=4)
            nets = (model.actor, model.critic)
            start = _weights(nets)
            for step in range(updates):
                done = (rng.random(cars) < 0.05).astype(np.float32)
                model.observe(draw(cars, seen), np.tanh(draw(cars, acts)), draw(cars), draw(cars, seen), done, 0 * done)
                model.learn(step / updates)
        else:
            model.recorded, model.target_kl, model.n_epochs, nets = recorded, None, 2, (model.policy,)
            start = _weights(nets)
            kept = model.rollout_buffer
            for name in ("observations", "actions", "log_probs", "advantages", "returns"):
                getattr(kept, name)[:] = draw(*getattr(kept, name).shape)
            kept.log_probs -= 3.0
            np.random.seed(0)
            model.train()
        ends.append(_weights(nets))
    return float((ends[0] - ends[1]).abs().mean()), float((ends[0] - start).abs().mean())


def _weights(nets) -> torch.Tensor:
    return torch.cat([p.detach().flatten().cpu().double() for net in nets for p in net.parameters()])


def exam_times(tracks: list[str], car: str, processes: int, skills: tuple[str, ...] = ("attack",), extras: tuple[str, ...] = (),
               driver: Path | None = None) -> dict[str, float]:
    """Seconds of the exams. `driver`: a saved model; without one the rule driver, whose laps are complete as those of a good driver.
    The first use also builds them."""
    from .driver import plain as plain_driver
    from .drills import Part as Final
    from .evaluate import RACE_REPORT_STARTS
    from .workers import Part, Workers, split

    parts, taken, path = split(tracks, processes), {}, driver and plain_driver(driver)

    def ask(workers, name: str, what: str, given: tuple) -> None:
        began = time.perf_counter()
        workers.ask(what, [given] * len(parts))
        taken[name] = time.perf_counter() - began

    cars = 4        # of every circuit; they only wait here
    workers = Workers(Part, [(first, names, len(tracks), cars, car, 0, skills, {"extras": extras}) for first, names in parts])
    try:
        for name, seed in (("first one", None), ("each one", None), ("second look", 1)):
            ask(workers, name, "measure", (path, seed))
    finally:
        workers.close()
    workers = Workers(Final, [(first, names, {"circuits": len(tracks), "car": car, "extras": extras}, RACE_REPORT_STARTS) for first, names in parts])
    try:
        ask(workers, "final exam with all drills", "both", (path,))
    finally:
        workers.close()
    return taken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algos", nargs="+", default=["ppo", "apprentice", "fasttd3", "flashsac"], choices=list(ALGORITHMS))
    parser.add_argument("--tracks", nargs="+", default=list(RACING_CIRCUITS))
    parser.add_argument("--course", action="store_true", help="the circuits and extras of course.py")
    parser.add_argument("--car", default="f1-2025-calibrated")
    parser.add_argument("--device", nargs="+", choices=["cpu", "cuda"], help="default: what a training would use")
    parser.add_argument("--processes", nargs="+", type=int, default=[4])
    parser.add_argument("--cars", nargs="+", type=int, help="default: what a training would use")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--plain", action="store_true", help="full 32-bit arithmetic")
    parser.add_argument("--half", choices=["on", "off"], help="16-bit networks for FastTD3 and FlashSAC, by themselves")
    parser.add_argument("--recorded", choices=["on", "off"], default="on", help="learning steps as one piece of work (recorded.py)")
    parser.add_argument("--check", action="store_true", help="whether recorded learning steps end with the weights of plain ones")
    parser.add_argument("--exams", action="store_true", help="time the exams instead, with the drills of --skills in those during training")
    parser.add_argument("--skills", nargs="*", default=["attack"], metavar="DRILL", help="with --exams; none for those of the first stage")
    parser.add_argument("--driver", type=Path, metavar="MODEL", help="with --exams: who takes them, instead of the rule driver")
    args = parser.parse_args()
    if args.course:
        args.tracks = list(RACING_MANY_CIRCUITS)
    extras = tuple(sorted(SEEN)) if args.course else ()
    torch.set_num_threads(args.threads)
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no graphics card"
    print(f"{os.cpu_count()} processors, {gpu}, torch {torch.__version__}, {len(args.tracks)} circuits", flush=True)
    if args.check:
        for algo, device in itertools.product(args.algos, args.device or ["cuda"]):
            apart, moved = recording_check(algo, device)
            print(f"{algo:11}{device:5} weights moved by {moved:.1e}, recorded and plain are {apart:.1e} apart (means)", flush=True)
        return
    if args.exams:
        for processes in args.processes:
            found = exam_times(args.tracks, args.car, processes, tuple(args.skills), extras, args.driver)
            print(f"{processes} processes  " + "  ".join(f"{name} {seconds:.1f} s" for name, seconds in found.items()), flush=True)
        return
    for algo, processes, cars in itertools.product(args.algos, args.processes, args.cars or [None]):
        usual = "cuda" if ALGORITHMS[algo][1] and torch.cuda.is_available() else "cpu"
        for device in args.device or [usual]:
            found = measure(algo, args.tracks, args.car, device, processes, cars, args.seconds, args.plain,
                            None if args.half is None else args.half == "on", recorded=args.recorded == "on",
                            extras=extras)
            parts = "  ".join(f"{name} {value:.1f}" for name, value in found.items() if name not in ("steps_per_s", "ms_per_step", "gb", "cars"))
            print(f"{algo:11}{device:5} {processes} processes {found['cars']:>5} cars{found['steps_per_s']:>10,.0f} steps/s "
                  f"{found['ms_per_step']:7.1f} ms a step, {found['gb']:.1f} GB of the graphics card: {parts}", flush=True)


if __name__ == "__main__":
    main()
