# Training and evaluation

All reinforcement-learning code lives in `src/f1sim/rl/` and talks to the simulator through standard Gymnasium and Stable-Baselines3 interfaces. Training never creates a `Telemetry` object or opens a viewer, so simulation stays fast.

## Environments

### Single-car (`F1Env`, `F1VecEnv`)

In single-car mode (`src/f1sim/rl/env.py`), every car drives alone on a random circuit with continuous action bounds `Box(-1.0, 1.0, (2,))` for steering and combined throttle or brake pedal. Episodes last up to 1,200 steps (60 seconds at 20 Hz) and end early if the car leaves the track or stalls below `0.1 m` progress for 60 steps (3 seconds).

The reward pays `0.02` per metre of forward progress, subtracts `2.0` for ending early, and applies a `0.01` penalty on steering jumps to prevent oscillation.

### Multi-car racing (`RacingEpisodes`)

In racing mode (`src/f1sim/rl/racing.py`), cars share a circuit in packs of five. The learner controls four cars while a rival rule driver (or a frozen older checkpoint) drives the fifth at a randomised pace between `0.80` and `0.97` of available grip.

Additional racing mechanics:

- **Curriculum.** Training starts with more solo driving and gradually shifts toward full pack racing via `src/f1sim/rl/stages.py`.
- **Crash-bin practice.** Half of non-grid spawns place cars 80 to 350 m before sections where the learner recently went off track.
- **Section deltas.** Drivers earn reward for beating their best and previous section times, matching the live delta shown on a real steering wheel.
- **Overtaking and defense.** Held passes pay `0.5` (`1.5` under `--race-focus`) to the passing car and deduct the same from the overtaken car.
- **Wear and contact penalties.** Tyres cost `24.0` per full stint life. Off-track running costs `0.1` per step. Contact costs `0.6` for the car that caused the hit and a third of that for the car that was hit.

## Algorithms

| Algorithm | Flag | Role in benchmarks |
| --- | --- | --- |
| FastTD3 | `fasttd3` | Active off-policy actor-critic with fast batched updates. |
| FlashSAC | `flashsac` | Active off-policy entropy-regularised learner. |
| PPO | `ppo` | Active on-policy baseline. |
| SAC | `sac` | Active off-policy baseline. |
| TQC | `tqc` | Active distributional critic learner. |
| Apprentice | `apprentice` | Active learner seeded with expert demonstrations before RL fine-tuning. |
| CrossQ | `crossq` | Kept in the repository for reference, excluded from rounds after a 96% crash rate. |

## Fair comparison rules

Every algorithm receives the same tuning budget (15 minutes) and the same final training budget (40 minutes of wall-clock time) enforced by `Budget` in `src/f1sim/rl/train.py`. Checkpoints also record fixed step marks at `100_000`, `250_000`, and `500_000` steps so you can compare progress at equal sample counts.

`Silverstone` and `Suzuka` are strictly held out from every training set. They measure how well a model generalises to circuits it never saw during training.

## Common commands

```bash
# Fast single-car run
uv run f1sim-train --algo fasttd3 --car f1-2025 --tracks Spielberg --minutes 40 --name my_fasttd3

# Multi-car racing run with all current opt-in training upgrades
uv run f1sim-train --algo fasttd3 --racing --upgraded --randomise --race-focus --decay \
  --car f1-2025-calibrated --tracks Spielberg Monza Sakhir Budapest --minutes 40 --name racing_fasttd3

# Evaluate any checkpoint on trained and held-out circuits
uv run f1sim-evaluate runs/racing_fasttd3/best.zip --tracks Spielberg Monza Silverstone Suzuka

# Multi-seed experiments and comparison reports
uv run f1sim-tune racing_many --seeds 0 1 2
uv run python -m f1sim.rl.compare many_circuits realistic_car
```

### Opt-in training flags

| Flag | What it enables |
| --- | --- |
| `--upgraded` | `RunningNorm` inside networks, `LayerNorm` critics, and 3-step returns (`src/f1sim/rl/upgrades.py`). |
| `--randomise` | Per-episode grip `[0.90, 1.10]` and drag `[0.95, 1.05]` variation. |
| `--race-focus` | Higher pass reward (`1.5`), slipstream and wheel-to-wheel bonuses, pedal-jerk penalty, and tighter grid starts. |
| `--decay` | Learning-rate decay across the wall-clock budget. |
| `--extras weather flags` | Adds weather variation and race-control flag responses inside `Cockpit`. |

## Saved run directory layout

Each run writes one folder under `runs/<name>/`:

- `best.zip` holds the highest-scoring checkpoint seen so far.
- `latest.zip` holds the most recent checkpoint.
- `config.json` records algorithm, car model, track list, flags, seed, and hardware settings.
- `manifest.json` records evaluation laps, crash rate, passes, and contacts for `best` and `latest`.
- `progress.jsonl` appends time-series metrics for live plotting in `f1sim-live`.

On Windows, `f1sim.rl.evaluate.load_policy` passes inference-only `custom_objects` so Linux-trained SB3 checkpoints load without `PosixPath` warnings.

## Remote training on Modal

`tools/cloud_train.py` runs large sweeps off your laptop. One 4-process worker uses roughly 2.2 GB of RAM locally, so cloud nodes handle parallel multi-seed rounds comfortably.

```bash
# Authenticate once
modal token new

# Launch 30 tuning runs (5 variants x 6 active algorithms)
modal run tools/cloud_train.py --stage tuning

# Launch 18 multi-seed final runs across 12 circuits
modal run tools/cloud_train.py --stage final
```

After pulling checkpoints into `runs/`, run `f1sim-evaluate` locally against `Silverstone` and `Suzuka` before letting the viewer use them on all circuits.
