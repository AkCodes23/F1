# Cloud RL driving model improvement plan (2026-12-21)

Target simulator is `f1sim` using frozen copies (`runs/_frozenN`) for fair cloud rounds. Constraints:

- `Silverstone` and `Suzuka` stay strictly held out for unseen-circuit testing.
- `CrossQ` stays excluded from comparison rounds (files kept).
- Equal time and equal hardware per algorithm (`rl/train.py`, `Budget`), without variant tuning rounds.
- Every algorithm trains on `f1-2025-calibrated` inside `racing_many` (12 circuits excluding `Silverstone` and `Suzuka`).

## 1. Current baseline (measured)

Measured cloud evaluations (`out/compare_racing/ppo.json`, `out/compare_racing/apprentice.json`):

| Model | Trained crash rate | Unseen crash rate (`Silverstone`, `Suzuka`) | Trained passes/car/min | Unseen passes/car/min | Trained contacts/car/min | Unseen contacts/car/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO | 28.1% | 70.0% | 0.23 | 0.14 | 2.62 | 1.98 |
| Apprentice | 27.3% | 61.7% | 0.02 | 0.03 | 0.16 | 0.66 |

Already active on `main`:

- `--upgraded` (`src/f1sim/rl/upgrades.py`) adds `RunningNorm` inside networks for PPO, Apprentice, SAC, and TQC, `LayerNorm` critics for SAC, TQC, and FastTD3, and 3-step returns for off-policy learners.
- `--randomise` (`rl/env.py`, `rl/racing.py`) adds per-episode grip `[0.90, 1.10]` and drag `[0.95, 1.05]` `[E]`, off by default.
- `racing_many` (`rl/tune.py`) covers 12 circuits excluding `Silverstone` and `Suzuka`, with `--seeds` sweep and `Budget.step_marks = (100_000, 250_000, 500_000)`.
- `rl/evaluate.py` provides Windows `PosixPath`-safe loading (`_INFERENCE_CUSTOM_OBJECTS`) and race-aware `RaceExam` evaluation.

The primary bottleneck is unseen-circuit crash rate (62% to 70%) and PPO contact rate (2.62 per car per minute).

## 2. Planned upgrades for cloud training

### A. Observation and state representation (`race/sights.py`, `race/cockpit.py`, `rl/racing.py`)

1. **Speed-scaled curvature lookahead.** Space preview stations by time horizon (`v * t_k` for `t_k` in `[0.15, 0.3, 0.6, 1.0, 1.6, 2.5, 3.8] s`) instead of fixed metres. Append upcoming peak curvature, signed direction, and distance to the next braking point.
2. **Explicit tyre, aero, and grip state.** Expose front and rear slip ratios and angles, tyre surface temperature error (`T - T_ideal`), remaining wear fraction, fuel load fraction, front and rear downforce loss from `wake_shift` (`FRONT_SHIFT = 0.29`), and left-right grip asymmetry when `split_yaw=True`.
3. **Structured multi-agent encoding.** Encode relative `(ds, dlat, dv_long, dv_lat)` and left-right wall clearance for the nearest 4 rivals. Include blue-flag, yellow, VSC, and SC speed-limit deltas plus pit-entry indicator (`Cockpit` and `Flags`).
4. **Short temporal memory.** Test 4-frame observation stacking first for all MLP and SB3 agents. Compare against a lightweight GRU actor-critic on cloud GPUs to estimate hidden grip, gusts, and tyre degradation from motion history.

### B. Reward shaping and credit assignment (`rl/racing.py`, `rl/stages.py`, `rl/passing.py`)

1. **Pedal-smoothness penalty.** Add a `|delta_pedal|` penalty alongside `STEER_CHANGE_COST` so policies modulate brakes smoothly instead of bang-bang full braking. This allows enabling `DrivetrainParams.slide_loss > 0`.
2. **Friction-circle and trail-braking shaping.** Add a small penalty for sustained tyre saturation beyond peak slip alongside `WEAR_COST = 24.0`.
3. **Refined curriculum (`rl/stages.py`).** Raise rival pace ceiling from `0.80` to `0.99` across the budget. Keep `SOLO_LEFT = 0.2` to retain clean-air pace. Expand `PRACTICE` crash-bin resampling to corner entries (`80` to `350 m` before bins) under varying fuel and wear.
4. **Braking-zone spacing penalty.** Penalize closing speed above safe braking room (`race/braking.py` distance) when directly behind another car. This targets PPO-style dive-bomb contacts without suppressing slipstream passes.
5. **Progressive weather and flag exposure.** Train a second stage with `extras=("weather", "flags")` so models learn drying lines, wet crossover braking, and VSC and SC delta compliance.

### C. Generalisation to unseen circuits (`Silverstone`, `Suzuka`)

1. **Expanded `--randomise` ranges.** Widen per-episode randomisation `[E]` to grip `[0.85, 1.15]`, aero balance (`aero_front` `+-5%`), fuel and mass `[5, 100 kg]`, compound age and surface temperature (`60` to `120 C`), wind speed `[0, 10 m/s]` and direction `[0, 2*pi]`, and small lateral and speed spawn jitter.
2. **Transformed training circuits.** Mirror the 12 training circuits left-right and apply mild curvature and width scaling during training. Keep `Silverstone` and `Suzuka` strictly untouched for evaluation.
3. **Diverse self-play league (`PAST_SHARE`).** Keep a rotating pool of past checkpoints saved every 250k steps across multiple seeds alongside `RuleDriver` paces `[0.85, 0.99]`.

### D. Algorithm and network architecture (`rl/algorithms.py`, `rl/upgrades.py`, `rl/parallel.py`, `rl/apprentice.py`)

1. **Imitation warm start and DAgger annealing.** Initialize PPO, SAC, TQC, FlashSAC, and FastTD3 with a short behavioral-cloning prefill from `ExpertDriver` and `RaceDrivers` across all 12 `racing_many` circuits, annealed linearly to 0 over the first 20% of the budget.
2. **Higher-capacity normalized critics on cloud GPUs.** Pair FastTD3 and FlashSAC with SimBa or residual MLPs, `LayerNorm`, and weight decay (`1e-4`), using distributional value heads on TQC and FastTD3 to capture rare crash tails.
3. **Beta policy head option.** Compare Beta-distributed bounded actions against squashed Gaussian (`tanh`) to avoid gradient saturation at full throttle and full brake.
4. **Phase-2 tactical head.** Once driving safety passes promotion gates, add discrete outputs via `Cockpit` for ERS mode (`race`, `deploy`, `harvest`), brake bias and migration, and pit request.

### E. Cloud infrastructure, reproducibility, and promotion gates

- **Recommended cloud node.** 16 to 32 vCPU, 24 to 32 GB RAM, and one L4, A10G, or RTX 4090 GPU. Runs `--processes 8` and `cars = 1024` to `2048` cleanly without hitting tight laptop RAM limits.
- **Throughput target.** Keep simulator step rate at or above 100k car-steps/s on CPU workers while the GPU processes off-policy updates.
- **Experiment protocol.**
  - Freeze the source tree under `runs/_frozenN`.
  - Use identical wall-clock budgets and step marks (`100k`, `250k`, `500k`, `1M`, `2M`) with `--seeds 0 1 2` per algorithm.
  - Evaluate all checkpoints on the 12 trained tracks and held-out `Silverstone` and `Suzuka` using `rl/evaluate.py` and `rl/compare.py`.
  - Keep only `latest.zip`, `best.zip`, `config.json`, `manifest.json`, and `progress.jsonl` per run folder.
- **Viewer promotion gates** (all required before replacing default `viewer/grand_prix.py` models):
  - Unseen-circuit crash rate (`Silverstone`, `Suzuka`): below 10% (down from 62% to 70%).
  - Trained-circuit crash rate: below 3% (down from 27% to 28%).
  - Flying lap ratio against pole: at most 1.03x.
  - Contacts per car per minute: below 0.30.
