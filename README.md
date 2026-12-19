# F1 RL Sim

Reinforcement-learning agents learn to drive a Formula 1 car around real circuits, at real scale, and you can watch
them learn in 3D.

![A PPO agent training live at the Red Bull Ring, with its telemetry panel](docs/images/training-live.jpg)

The simulator core is headless Python (numpy, scipy and a numba-compiled step), so training runs far faster than real
time. A separate 3D viewer draws what the core computes and never feeds back into it. Lap times are compared with the
fastest real qualifying laps of 2023 to 2025.

## What is in it

- **16 circuits** at 1:1 scale, with height and banking where a source gives them: Monza, Silverstone, Spa, Suzuka,
  Melbourne, Catalunya, Budapest, Spielberg, Sakhir, Yas Marina, Montreal, Austin, Monaco, Singapore, Jeddah and Baku.
- **Two cars.** A simple point-mass car for fast experiments, and a 2025-style car whose parameters are fitted to real
  laps, with optional effects: tyre compounds and wear, ride height and porpoising, power-unit and brake modes,
  rain and a drying line, wind, rubber and marbles. Every effect is off by default, so earlier results stay
  bit-identical.
- **Seven learning algorithms** behind one Gymnasium environment: PPO, SAC, TQC, CrossQ, FlashSAC, FastTD3, and an
  "apprentice" that starts from a hand-built expert driver.
- **A fair comparison harness.** Every algorithm gets the same tuning budget and the same wall-clock training budget,
  run side by side, so no method wins by getting more compute.
- **Race weekend rules**: qualifying, parc fermé, pit stops and strategy, points.
- **Two viewers.** An Ursina viewer (pure Python) for live training and races, and an experimental Godot 4 viewer
  with TV cameras, a timing tower and replays.

![All twelve original circuits from the overview camera](docs/images/circuits.jpg)

## Early results

Best lap at Spielberg after 15 minutes of tuning per algorithm (real pole: 62.94 s). One run per setting, so small
gaps may be luck. The longer multi-circuit finals are still to run.

| Algorithm | Best lap | Gap to real pole |
|---|---|---|
| Apprentice | 67.00 s | +4.06 s |
| FastTD3 | 68.08 s | +5.14 s |
| PPO | 68.65 s | +5.71 s |
| FlashSAC | 74.55 s | +11.61 s |
| TQC | 82.75 s | +19.81 s |
| SAC | 86.73 s | +23.79 s |
| CrossQ | 94.40 s | +31.46 s |

The apprentice learns from an expert's demonstrations first; every other algorithm starts from nothing.

## Getting started

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Developed on Windows; the core and tests also run on Linux.

```bash
uv sync --extra viewer --extra train   # core, 3D viewer and the RL libraries
uv run f1sim-view Suzuka               # fly around a circuit
uv run f1sim-train --algo ppo --tracks Spielberg --minutes 5
uv run f1sim-evaluate runs/<run>/best.zip --tracks Spielberg
uv run f1sim-watch runs/<run> --expert # one driver at several stages of training, plus the expert
uv run f1sim-drive --rival expert      # drive yourself against the expert
uv run f1sim-live                      # watch every run that is training right now
uv run pytest                          # tests
```

In the circuit viewer, Left and Right change circuit, Space switches between the ride and the overview, right-drag
orbits, scroll zooms and Esc quits. See [`godot/README.md`](godot/README.md) for the Godot viewer.

## Layout

| Path | What it holds |
|---|---|
| `src/f1sim/track/` | Circuits, centreline geometry, lap progress, meshes. numpy and scipy only. |
| `src/f1sim/car/`, `src/f1sim/sim/` | Car parameters, the compiled physics step and the optional effects. |
| `src/f1sim/race/` | Grids, wake and contact, pit stops, strategy, points, race telemetry. |
| `src/f1sim/rl/` | The Gymnasium environment, the algorithms, training, tuning and the comparison. |
| `src/f1sim/viewer/` | The Ursina viewer and the bridge to Godot. |
| `godot/` | The Godot 4 viewer. |
| `tools/` | Scripts that build the circuit data and fit the car. |
| `data/` | Circuit data, with sources in each folder's `SOURCE.md`. |
| `docs/` | The realism plan and feature notes. |

## Real-lap reference data

Lap-time and corner checks compare against real qualifying laps from [OpenF1](https://openf1.org). That telemetry is
not included here. Fetch it for your own use with `uv run python tools/fetch_real_laps.py`; tests that need it skip
when it is missing.

## Known limits

- No tyre-level contact model yet: grip is per axle, and track limits are checked at one point.
- Widths of the seven rebuilt circuits come from one FIA figure per circuit, so narrow and wide sections are averaged.
- Steering angles of real F1 cars are not published, so steering is only ever estimated.

## Data and licences

The code is under the MIT licence (see [`LICENSE`](LICENSE)). The circuit data keeps its own licences:
TUMFTM racetrack-database under LGPL-3.0 ([`data/tracks/`](data/tracks/SOURCE.md)) and bacinger/f1-circuits under
MIT ([`data/tracks_v2/`](data/tracks_v2/SOURCE.md)).

This is an unofficial hobby project. It is not affiliated with Formula 1, the FIA or any team. F1 and Formula 1 are
trademarks of Formula One Licensing B.V. Liveries in the viewer are original designs.
