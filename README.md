# F1 RL Sim

Reinforcement-learning agents learn to drive a Formula 1 car around real circuits, at real scale, and you can watch
them learn in 3D.

![A PPO agent training live at the Red Bull Ring, with its telemetry panel](docs/images/training-live.jpg)

The simulator core is headless Python (numpy, scipy and a numba-compiled step), so training runs far faster than real
time. A separate 3D viewer draws what the core computes and never feeds back into it. Lap times are compared with the
fastest real qualifying laps of 2023 to 2025.

## What is in it

- **23 of the 24 circuits of 2025** at 1:1 scale, with height and banking where a source gives them, and run-off,
  barriers and catch fences from OpenStreetMap where they are mapped. Las Vegas is built but waits for a better width.
- **Three cars.** A simple point-mass car for fast experiments; a 2025-style car whose parameters are fitted to real
  laps; and `f1-2025-calibrated`, which corrects its braking, power and drag after a check against real laps (see
  [`docs/CALIBRATION.md`](docs/CALIBRATION.md)). Optional effects, each off by default so earlier results stay
  bit-identical: separate left and right wheels, tyre compounds, wear and pressure, engine temperature, ride height and
  porpoising, power-unit and brake modes, rain with a forecast and a drying line, wind, rubber and marbles, and damage
  and mechanical failures.
- **Seven learning algorithms** behind one Gymnasium environment: PPO, SAC, TQC, CrossQ, FlashSAC, FastTD3, and an
  "apprentice" that starts from a hand-built expert driver.
- **A fair comparison harness.** Every algorithm gets the same tuning budget and the same wall-clock training budget,
  run side by side, so no method wins by getting more compute.
- **Full races** of up to 22 cars: qualifying, parc fermé, pit stops and strategy, fuel and tyre saving, race control
  with yellow flags, safety cars, blue flags and penalties, and points. Race drivers follow a minimum-lap-time racing line.
- **Season mode**: a whole championship, one weekend at a time, with power-unit parts that wear across rounds.
- **Two viewers.** An Ursina viewer (pure Python) for live training and Grands Prix, with seven telemetry pages,
  click-to-onboard cameras and a car you can drive yourself. And an experimental Godot 4 viewer with TV cameras, an
  automatic TV director, a timing tower, original liveries and replays.

![All twelve original circuits from the overview camera](docs/images/circuits.jpg)

## First comparison

Each algorithm trained for 40 minutes of wall-clock time. Pace is lap time divided by the real pole lap, so 1.00 is
pole and lower is faster. The rule-based expert driver is shown for reference.

| Algorithm | 14 circuits: completed | 14 circuits: pace | 14 circuits: crash rate | Realistic car, Spielberg: pace | 2 unseen circuits: completed |
|---|---|---|---|---|---|
| FlashSAC | 14 | 1.14 | 0.1% | 1.01 | 1 |
| FastTD3 | 14 | 1.14 | 0.6% | 0.99 | 0 |
| Apprentice | 14 | 1.08 | 1.0% | 0.99 | 0 |
| PPO | 11 | 1.17 | 19% | 1.00 | 1 |
| TQC | 11 | 1.35 | 13% | 1.19 | 2 |
| SAC | 9 | 1.29 | 22% | 1.23 | 1 |
| CrossQ | 0 | n/a | 96% | 1.45 | 0 |
| *Rule-based expert* | *14* | *1.07* | *0.9%* | *1.05* | *2* |

Silverstone and Suzuka are held out as the unseen circuits. How far to trust this:

- **One run per algorithm.** Small gaps, such as FlashSAC against FastTD3, are ties.
- **Laps at or under 1.00 do not mean the agents beat real drivers.** Most likely the simulated car is still slightly
  too fast. The check against real lap data has not been done yet.
- **Pace counts completed circuits only,** which flatters PPO, TQC and SAC.
- **The apprentice starts from the expert's demonstrations,** so its lead is not learned from scratch. On 14 circuits it
  roughly matches the expert.
- **The best saved model of each run is used.** FastTD3 was unstable late in its realistic-car run.
- **Equal time, not exactly equal compute.** FlashSAC ran faster after the others finished, other jobs shared the
  machine during some runs, and the tuning setups were not identical.
- **No algorithm generalises well yet** to circuits it has not trained on.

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
uv run python -m f1sim.viewer.grand_prix --cars 22 --laps 10 --drive   # a Grand Prix, with you on the grid
uv run f1sim-season new --file seasons/first.json --cars 22   # start a season
uv run f1sim-season next --file seasons/first.json            # run its next weekend
uv run pytest                          # tests
```

In the circuit viewer, Left and Right change circuit, Space switches between the ride and the overview, right-drag
orbits, scroll zooms and Esc quits. See [`godot/README.md`](godot/README.md) for the Godot viewer.

## Layout

| Path | What it holds |
|---|---|
| `src/f1sim/track/` | Circuits, centreline geometry, lap progress, meshes. numpy and scipy only. |
| `src/f1sim/car/`, `src/f1sim/sim/` | Car parameters, the compiled physics step and the optional effects. |
| `src/f1sim/race/` | Grids, wake and contact, pit stops, strategy, race control, damage handling, points, telemetry. |
| `src/f1sim/rl/` | The Gymnasium environment, the algorithms, training, tuning and the comparison. |
| `src/f1sim/viewer/` | The Ursina viewer and the bridge to Godot. |
| `godot/` | The Godot 4 viewer. |
| `tools/` | Scripts that build the circuit data and fit the car. |
| `data/` | Circuit data, with sources in each folder's `SOURCE.md`. |
| `docs/` | The realism plan, feature notes and the car calibration. |

## Real-lap reference data

Lap-time and corner checks compare against real laps from [OpenF1](https://openf1.org). Some values in the code and
data are derived from it (track heights, pit-stop and wind statistics, the car calibration) and are credited where
used. The raw telemetry is not included here. Fetch it for your own use with `uv run python tools/fetch_real_laps.py`; tests that need it skip
when it is missing.

## Known limits

- Pit lanes are estimated, not the real ones.
- Trained models learned alone, without traffic, pits, wear or weather. In races, rules take over in traffic and near
  the pits for 20 to 50% of the time.
- Widths of the seven rebuilt circuits come from one FIA figure per circuit, so narrow and wide sections are averaged.
- Steering angles of real F1 cars are not published, so steering is only ever estimated.

## Data and licences

The code is under the MIT licence (see [`LICENSE`](LICENSE)). The circuit data keeps its own licences:
TUMFTM racetrack-database under LGPL-3.0 ([`data/tracks/`](data/tracks/SOURCE.md)), bacinger/f1-circuits under
MIT ([`data/tracks_v2/`](data/tracks_v2/SOURCE.md)), and run-off and barriers derived from OpenStreetMap,
© OpenStreetMap contributors, under the Open Database License 1.0 ([`data/runoff/`](data/runoff/SOURCE.md)).

This is an unofficial hobby project. It is not affiliated with Formula 1, the FIA or any team. F1 and Formula 1 are
trademarks of Formula One Licensing B.V. Teams, liveries and trackside boards in the viewer are invented.
