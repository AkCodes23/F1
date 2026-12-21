# F1 RL Sim

![Two unbranded open-wheel Formula 1 cars racing wheel to wheel on an alpine mountain circuit at golden hour](docs/images/hero-banner.jpg)

F1 RL Sim is a headless Formula 1 physics and reinforcement-learning simulator with a separate Ursina 3D viewer. Agents drive 23 active circuits at 1:1 scale, compete in 16-car races, and train faster than real time with a Numba-compiled physics core.

Measured throughput on 64 cars at Spielberg is 138,051 car-steps per second with default effects enabled. Turning on `split_yaw` and `dirty_air_heating` keeps throughput at 139,595 car-steps per second.

## Race viewer screenshots

![Sixteen-car mixed-algorithm race at Red Bull Ring, Spielberg with alpine background, rubber racing groove, grid boxes, and live timing tower](docs/images/race-spielberg.jpg)

![Sixteen-car mixed-algorithm race at Sakhir, Bahrain with desert palms, pit garages, and live timing tower](docs/images/race-sakhir.jpg)

## What is in it

- **23 active circuits out of 24 built.** Tracks sit at 1:1 scale with elevation, banking, DRS zones, and OpenStreetMap-derived run-off and barriers where mapped. Las Vegas is built and waits for better road width data.
- **Three car models.** `f1` is a simple point-mass car for quick experiments. `f1-2025` is a dynamic car fitted to real laps. `f1-2025-calibrated` adds circuit wing levels and calibrated drag, power, braking, and tyre grip (see [docs/CALIBRATION.md](docs/CALIBRATION.md)). `f1` and `f1-2025` stay bit-identical via `tests/test_simple_car_unchanged.py`.
- **Opt-in physics effects.** Each effect defaults to off and lives behind `f1sim.sim.effects`: separate left and right wheels, split-mu yaw torque, tyre compounds (`C1` to `C6`), thermal wear and pressure, brake disc temperatures, cooling and dirty-air intake heating, ride height and porpoising, power unit and ERS limits, rain with a drying line, wind, rubber and marbles, and damage.
- **Six active RL algorithms and one archived.** FastTD3, FlashSAC, PPO, SAC, TQC, and an imitation-seeded Apprentice sit behind one Gymnasium interface. CrossQ remains in the tree but is excluded from comparison rounds after a 96% crash rate.
- **Equal-budget training and Modal cloud launcher.** Every algorithm gets the same tuning time and the same wall-clock training budget. `tools/cloud_train.py` launches 30 tuning jobs and 18 multi-seed final jobs on Modal across 12 circuits with `Silverstone` and `Suzuka` held out.
- **16-car races and seasons.** Races include qualifying, pit stops and strategy, fuel and tyre saving, yellow flags, VSC, safety cars, red flags, blue flags, penalties, and championship points. Opt-in `--aggressive` switches rule drivers to tighter overtaking and defense.
- **Separate Ursina 3D viewer.** The viewer reads simulator state one way and includes a mixed-algorithm grid (`--mixed`), live timing tower, seven telemetry pages, chase and onboard cameras, weather controls, ERS mode toggles, keyboard takeover on any car, and binary `.f1replay` recording.

## Circuits

![All 24 Formula 1 circuits at 1:1 scale coloured by elevation with start lines marked](docs/images/circuits-atlas.png)

`Silverstone` and `Suzuka` are never used for training. They test how trained models drive on unseen circuits.

## Architecture

![System architecture diagram showing headless core, RL training layer, strict one-way boundary, and separate Ursina 3D viewer](docs/images/architecture.png)

| Path | Contents |
| --- | --- |
| `src/f1sim/track/` | 24 circuits (`catalog.py` flat legacy layouts, `catalog_v2.py` elevation, banking, and DRS), run-off, bumps, climate, and racing-line solvers. |
| `src/f1sim/car/` | Car parameters (`f1`, `f1-2025`, `f1-2025-calibrated`), compounds, condition kernel, setups, and circuit wings. |
| `src/f1sim/sim/` | Numba-compiled physics step, composable `Effect` modules, weather, ride height, power unit, cooling, damage, wheels, and rule-based `ExpertDriver`. |
| `src/f1sim/race/` | 16-car races, wake and slipstream, overtaking, pit stops and strategy, race control, seasons, roster definitions, and model-driver integration. |
| `src/f1sim/rl/` | Gymnasium single-car and racing environments, algorithms, wall-clock and step-mark training, evaluation, tuning, and comparison tools. |
| `src/f1sim/viewer/` | Separate Ursina 3D viewer, HUD and telemetry pages, replay recording, and session runners. Headless packages never import `f1sim.viewer`. |
| `tools/` | Track builders, calibration scripts, diagnostic race logs, tyre plan generators, and `cloud_train.py`. |
| `data/` | Circuit layouts and OpenStreetMap-derived run-off data. Source licences appear in each `SOURCE.md`. |
| `docs/` | [FEATURES.md](docs/FEATURES.md), [CALIBRATION.md](docs/CALIBRATION.md), [REALISM_PLAN.md](docs/REALISM_PLAN.md), [CLOUD_RL_PLAN_2026-12-21.md](docs/CLOUD_RL_PLAN_2026-12-21.md), and [CAR_PHYSICS_ROADMAP_2026-12-21.md](docs/CAR_PHYSICS_ROADMAP_2026-12-21.md). |

## First comparison

Each algorithm trained for 40 minutes of wall-clock time. Pace is lap time divided by the real pole lap, so 1.00 equals pole and lower is faster. The rule-based expert driver is included for reference.

| Algorithm | 14 circuits completed | 14 circuits pace | 14 circuits crash rate | Realistic car, Spielberg pace | 2 unseen circuits completed |
| --- | --- | --- | --- | --- | --- |
| FlashSAC | 14 | 1.14 | 0.1% | 1.01 | 1 |
| FastTD3 | 14 | 1.14 | 0.6% | 0.99 | 0 |
| Apprentice | 14 | 1.08 | 1.0% | 0.99 | 0 |
| PPO | 11 | 1.17 | 19% | 1.00 | 1 |
| TQC | 11 | 1.35 | 13% | 1.19 | 2 |
| SAC | 9 | 1.29 | 22% | 1.23 | 1 |
| CrossQ | 0 | n/a | 96% | 1.45 | 0 |
| *Rule-based expert* | *14* | *1.07* | *0.9%* | *1.05* | *2* |

Silverstone and Suzuka are the two unseen circuits. Limits of this table:

- **Single seed per algorithm.** Small differences, such as FlashSAC against FastTD3, sit within run noise.
- **Pace below 1.00 does not beat real drivers.** On `f1-2025`, the simulated car may still run faster than reality in some corners.
- **Completed-circuit averages.** Pace counts completed circuits only, which favours PPO, TQC, and SAC.
- **Imitation warm start.** Apprentice starts from expert demonstrations, so its early lead does not come from scratch.
- **Best checkpoint selection.** Each entry uses the best saved checkpoint. FastTD3 lost stability late in its realistic-car run.
- **Wall-clock limits.** Equal time does not equal identical step count when algorithms differ in update speed.
- **Unseen-track generalisation.** No algorithm finishes both held-out circuits reliably yet.

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Core packages (NumPy, SciPy, Numba, Gymnasium) run headless without Ursina or PyTorch.

```bash
# Install core, 3D viewer, and RL training dependencies
uv sync --extra viewer --extra train

# Fly around a circuit
uv run f1sim-view Suzuka

# Watch a 16-car mixed-algorithm aggressive race at Spielberg
uv run python -m f1sim.viewer.grand_prix --track Spielberg --mixed --aggressive --cars 16 --laps 10

# Drive yourself, watch saved runs, or watch live training
uv run f1sim-drive --track Spielberg --car f1-2025-calibrated
uv run f1sim-watch runs/<run> --expert
uv run f1sim-live

# Record a binary .f1replay file while driving
uv run f1sim-drive --track Spielberg --record out/drive.f1replay

# Run a championship season
uv run f1sim-season new --file seasons/first.json --cars 16
uv run f1sim-season next --file seasons/first.json
```

### Training and evaluation

```bash
# Single-car or multi-car racing training with opt-in flags
uv run f1sim-train --algo fasttd3 --car f1-2025 --tracks Spielberg --minutes 40 --name my_run
uv run f1sim-train --algo fasttd3 --racing --upgraded --randomise --race-focus --car f1-2025-calibrated --tracks Spielberg Monza Sakhir Budapest

# Evaluate a saved checkpoint (reads car, tracks, and racing mode from config.json)
uv run f1sim-evaluate runs/racing_fasttd3/best.zip --tracks Spielberg

# Launch remote tuning or multi-seed training on Modal (requires `modal token new`)
modal run tools/cloud_train.py --stage tuning
modal run tools/cloud_train.py --stage final

# Tests and lint
uv run pytest -m "not slow and not viewer" -q
uv run ruff check src tests
```

In the 3D viewer, use `Tab` to switch cars, `T` to toggle telemetry, `P` to cycle telemetry pages, `G` to take over or release the followed car, `V` to change weather, `E` to cycle battery mode, `R` to restart, and `Esc` to quit.

## Real-lap reference data

Lap-time and corner checks compare against real laps from [OpenF1](https://openf1.org). Values derived from OpenF1 (heights, DRS zones, pit-stop and wind statistics, and car calibration figures) are credited where used. Raw telemetry stays out of this repository. Fetch it locally with:

```bash
uv run python tools/fetch_real_laps.py
```

Tests that require raw OpenF1 files skip when `data/reference/` is absent.

## Known limits

- Current racing checkpoints on disk were trained on 4 circuits (`Spielberg`, `Monza`, `Sakhir`, `Budapest`). In `grand_prix.py`, models fall back to rule-based driving on other circuits and carry `(rules)` next to their name because unseen-track crash rates remain high (62% to 70% in earlier runs).
- Pit lanes are approximate estimates, not surveyed geometry.
- Widths of seven rebuilt circuits use one FIA reference width across the entire lap, so narrow and wide corners average out.
- Real F1 steering angles are not published, so steering behaviour is checked indirectly through path and corner speed.
- On `f1-2025-calibrated`, ideal laps at Spielberg, Monza, and Spa are 1.4% to 2.6% slower than real qualifying laps, while slow corners on estimated-width circuits run 9% to 23% faster.

## Licences and notices

Simulator source code is licensed under the MIT License. See [LICENSE](LICENSE). Circuit data, run-off data, and third-party attributions are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

This is an unofficial open-source project. It is not affiliated with Formula 1, the FIA, or any team. F1 and Formula 1 are trademarks of Formula One Licensing B.V. `LIVERIES` defines 11 original invented teams; optional real team names in `TEAMS` and local emblems in `data/local/logos/` are kept for personal, non-commercial use.
