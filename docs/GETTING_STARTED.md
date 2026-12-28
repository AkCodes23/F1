# Getting started

This simulator runs on Python 3.12 with [uv](https://docs.astral.sh/uv/). Development happens on Windows, and the headless core and tests also run on Linux.

## Installation

Install only what you need. The physics core does not pull in Ursina or PyTorch.

```bash
# Headless physics core and tests only (NumPy, SciPy, Numba, Gymnasium)
uv sync

# Add the Ursina 3D viewer
uv sync --extra viewer

# Add Stable-Baselines3, sb3-contrib, and PyTorch for RL training
uv sync --extra viewer --extra train
```

If you train locally on an NVIDIA GPU, install a CUDA build of PyTorch inside your training environment instead of the default CPU wheel.

## First runs

```bash
# Fly around a circuit (23 active circuits)
uv run f1sim-view Suzuka

# Drive yourself against the rule-based expert
uv run f1sim-drive --track Spielberg --car f1-2025-calibrated --rival expert

# Watch a saved run alongside the expert
uv run f1sim-watch runs/racing_fasttd3 --expert

# Watch active training runs live
uv run f1sim-live
```

## Full 16-car Grands Prix

`f1sim.viewer.grand_prix` runs the full race stack, including pit stops, tyre wear, fuel burn, battery deployment, weather, damage, flags, safety cars, and red flags.

```bash
# 16-car race with all trained algorithms (2 seats each) plus 4 rule-based baseline cars
uv run python -m f1sim.viewer.grand_prix --track Spielberg --mixed --aggressive --cars 16 --laps 10

# Pure rule-based field with rain, standing water, and wind
uv run python -m f1sim.viewer.grand_prix --track Silverstone --cars 16 --laps 10 --rain 6 --water 1.2 --wind 5

# Add a car you control at the back
uv run python -m f1sim.viewer.grand_prix --track Sakhir --cars 15 --laps 10 --drive

# Save full 20 Hz CSV/JSONL telemetry and a binary replay at the same time
uv run python -m f1sim.viewer.grand_prix --track Spielberg --cars 16 --laps 5 --log out/spielberg_log --record out/spielberg.f1replay
```

Pit-stop summary tables go to `out/pit_stops/` automatically when a race finishes.

## Season mode

Season mode runs a full championship one weekend at a time, with wearing power-unit parts carried across rounds.

```bash
uv run f1sim-season new --file seasons/first.json --cars 16
uv run f1sim-season next --file seasons/first.json
```

The race window drives the same season: practice, sprint and qualifying are run in the background, you watch (or drive, with `G`) the Grand Prix, and its result goes into the file. `Y` shows the calendar and the standings, `R` goes on to the next round.

```bash
uv run python -m f1sim.viewer.grand_prix --season                       # seasons/season.json, begun if it is not there
uv run python -m f1sim.viewer.grand_prix --season seasons/first.json
```

## Viewer controls

### Race and live viewers

`H` lists every key that works in the open window; that list is made from the table that handles the keys (`viewer/keys.py`), so trust it over this one.

| Key | Action |
| --- | --- |
| `Tab` | Switch the followed car |
| `Left click` on a car | Jump into its onboard camera |
| `C` | Cycle camera view (chase, television, helicopter, onboard) |
| `Q` | Picture quality: low, medium, high (`--quality` sets it at the start) |
| `T` | Toggle the pit-wall telemetry panel |
| `P` | Next telemetry page |
| `1` to `0` | Jump directly to a telemetry page tab |
| `G` | Take over the followed car or hand it back. Its driver keeps a rolling car until your first driving key |
| `J` | Driving help: standard, expert or off (kept in `~/.f1sim/viewer.json`) |
| `Z` / `X` | Steering keys calmer or sharper, in five steps (kept in `~/.f1sim/viewer.json`) |
| `Enter` | Pause, or go on |
| `V` | Choose the weather |
| `E` | Cycle battery deployment mode while driving (`race`, `deploy`, `harvest`) |
| `K` | Replay the most recent pit stop |
| `M` | Open the circuit menu (pauses simulation) |
| `,` / `.` | Previous or next circuit |
| `-` / `+` | Slow down or speed up playback |
| `R` | Restart the current race with a new random seed; press it twice while you drive |
| `B` | Call for new tyres while driving, or take it back |
| `L` | Racing line and braking points |
| `I` | Steering wheel and pedals, or the short panel |
| `O` | Track map |
| `Y` | Season: calendar, drivers and teams |
| `N` | Sound off or on |
| `[` / `]` | Softer or louder (kept in `~/.f1sim/viewer.json`) |
| `H` | List of every key |
| `Esc` | Close what is open, or quit; press it twice while you drive |

While you drive, `Tab`, `Q`, `,` and `.` do nothing and `C` changes only between chase and onboard, so that a wrong key cannot cost you the race.

**Driving help.** A key is all or nothing, and full throttle in a bend spins an F1 car. *Standard* keeps pedals and steering within what the tyres hold and catches small slides. *Expert* only presses and turns more gently. *Off* passes the keys on as they are. The brake wins when throttle and brake are held together. The help changes what you ask of the car, never the car, and the other drivers do not have it.

**Steering sensitivity.** `Z` and `X` choose how fast the wheel follows the keys, from 1 (calm) to 5 (sharp); 3 is the usual setting. A held key turns the wheel equally far at every setting. A gamepad is not affected.

### Circuit flythrough (`f1sim-view`)

Use `Left` and `Right` to change circuits, `Space` to switch between ride and overview, right-drag to orbit, scroll to zoom, and `Esc` to quit.

## Troubleshooting

**Why do algorithm cars show `(rules)` next to their names?**
In `src/f1sim/viewer/grand_prix.py`, each model runs only on circuits listed in its `manifest.json`. Current checkpoints were trained on `Spielberg`, `Monza`, `Sakhir`, and `Budapest`, because earlier unseen-track crash rates sat between 62% and 70%. On any other circuit, the viewer falls back to rule-based driving and appends `(rules)`. Pick one of those four circuits to watch the neural policies drive directly, or retrain across all 12 circuits with `tools/cloud_train.py`.

**Tests that mention OpenF1 skip automatically.**
Raw telemetry from OpenF1 is not stored in the repository. Run `uv run python tools/fetch_real_laps.py` if you want to fetch `data/reference/` locally for calibration checks.

**Off-screen screenshots on Windows.**
You can capture a frame without keeping a window open by passing `--screenshot out/frame.png --after 10` to any viewer entry point. Headless Linux CI skips `tests/test_viewer.py` and tests marked `viewer`.
