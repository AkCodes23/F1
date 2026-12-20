# Cloud RL Driving Model Improvement Plan (2026-12-21)

Owner: the maintainer. Target simulator: `F1-RL-Sim` (frozen copies `runs/_frozenN` for fair cloud rounds).
Hard constraints from `RULES.md`:
- `Silverstone` and `Suzuka` are strictly held out for unseen-circuit testing.
- `CrossQ` stays dropped from rounds (files kept).
- Equal time and equal hardware per algorithm (`rl/train.py`, `Budget`), no variant tuning rounds.
- Every algorithm trains on `"f1-2025-calibrated"` inside `racing_many` (12 circuits excluding `Silverstone` and `Suzuka`).

## 1. Current Baseline (Measured)

Measured cloud evaluations (`out/compare_racing/ppo.json`, `out/compare_racing/apprentice.json`):

| Model | Trained crash rate | Unseen crash rate (`Silverstone`, `Suzuka`) | Trained passes/car/min | Unseen passes/car/min | Trained contacts/car/min | Unseen contacts/car/min |
|---|---:|---:|---:|---:|---:|---:|
| PPO | `28.1%` | `70.0%` | `0.23` | `0.14` | `2.62` | `1.98` |
| Apprentice | `27.3%` | `61.7%` | `0.02` | `0.03` | `0.16` | `0.66` |

Already wired and verified on `main`:
- `--upgraded` (`src/f1sim/rl/upgrades.py`): `RunningNorm` inside networks for `PPO`/`Apprentice`/`SAC`/`TQC`, `LayerNorm` critics for `SAC`/`TQC`/`FastTD3`, 3-step returns for off-policy learners.
- `--randomise` (`rl/env.py`, `rl/racing.py`): per-episode grip `[0.90, 1.10]` and drag `[0.95, 1.05]` `[E]`, off by default.
- `racing_many` (`rl/tune.py`): 12 circuits excluding `Silverstone` and `Suzuka`, with `--seeds` sweep and `Budget.step_marks = (100_000, 250_000, 500_000)`.
- `rl/evaluate.py`: Windows `PosixPath`-safe loading (`_INFERENCE_CUSTOM_OBJECTS`) and race-aware `RaceExam` evaluation.

Primary bottleneck: **unseen-circuit crash rate (`62% to 70%`) and aggressive PPO contact rate (`2.62/car/min`)**.

## 2. High-Leverage Upgrades for Cloud Training

### A. Observation and State Representation (`race/sights.py`, `race/cockpit.py`, `rl/racing.py`)
1. **Speed-scaled curvature lookahead**: Space preview stations by time horizon (`v * t_k` for `t_k in [0.15, 0.3, 0.6, 1.0, 1.6, 2.5, 3.8] s`) instead of fixed metres, and append upcoming peak curvature, signed direction, and distance to the next braking point.
2. **Explicit tyre, aero, and grip state**: Expose front/rear slip ratios/angles, tyre surface temperature error (`T - T_ideal`), remaining wear fraction, fuel load fraction, front/rear downforce loss from `wake_shift` (`FRONT_SHIFT = 0.29`), and left/right grip asymmetry when `split_yaw=True`.
3. **Structured multi-agent encoding**: Encode relative `(ds, dlat, dv_long, dv_lat)` and left/right wall clearance for the nearest 4 rivals, plus blue-flag, yellow/VSC/SC speed-limit delta, and pit-entry indicator (`Cockpit` / `Flags`).
4. **Short temporal memory**: Test 4-frame observation stacking (cheap, works with all MLP/SB3 agents) first, then compare against a lightweight GRU actor-critic on cloud GPUs to estimate hidden track grip, gusts, and tyre degradation from motion history.

### B. Reward Engineering and Credit Assignment (`rl/racing.py`, `rl/stages.py`, `rl/passing.py`)
1. **Pedal-smoothness penalty**: Add `|delta_pedal|` penalty alongside `STEER_CHANGE_COST` so policies modulate brakes smoothly instead of bang-bang full braking. This unlocks enabling `DrivetrainParams.slide_loss > 0` without constant lock-ups.
2. **Friction-circle and trail-braking shaping**: Add a small penalty for sustained tyre saturation beyond peak slip (`wear` + `grain` cost already exist in `WEAR_COST = 24.0`; add explicit peak-slip/lock-up cost so agents trail-brake into corners cleanly).
3. **Refined curriculum (`rl/stages.py`)**: Progressively raise rival pace ceiling (`0.80 -> 0.99`) across the budget, keep `SOLO_LEFT = 0.2` to avoid forgetting clean-air pace, and expand `PRACTICE` crash-bin resampling to include corner entries (`80..350 m` before bins) under varying fuel and wear.
4. **Braking-zone spacing penalty**: Penalize closing speed above safe braking room (`race/braking.py` distance) when directly behind another car, lowering PPO-style dive-bomb contact rates (`2.62/car/min`) without suppressing legitimate slipstream passes.
5. **Progressive weather and flag exposure**: Train a second stage with `extras=("weather", "flags")` so models learn drying lines, wet crossover braking, and VSC/SC delta compliance.

### C. Generalization to Unseen Circuits (`Silverstone`, `Suzuka`)
1. **Expanded `--randomise` domain randomisation**: Widen per-episode randomisation `[E]` to grip `[0.85, 1.15]`, aero balance (`aero_front` `+-5%`), fuel/mass `[5, 100 kg]`, compound/age/temperature (`surface` `60..120 C`), wind speed `[0, 10 m/s]` and direction `[0, 2*pi]`, and small lateral/speed spawn jitter.
2. **Synthetic / transformed training circuits**: Mirror existing 12 training circuits left-right and apply mild curvature/width scaling during training to multiply corner diversity while keeping `Silverstone` and `Suzuka` strictly untouched for evaluation.
3. **Diverse self-play league (`PAST_SHARE`)**: Maintain a rotating pool of past checkpoints saved at every `250k` steps across multiple seeds alongside `RuleDriver` paces `[0.85, 0.99]` so policies do not overfit to one opponent style.

### D. Algorithm and Network Architecture (`rl/algorithms.py`, `rl/upgrades.py`, `rl/parallel.py`, `rl/apprentice.py`)
1. **Imitation warm-start + DAgger annealing**: Initialize `PPO`, `SAC`, `TQC`, `FlashSAC`, and `FastTD3` with a short behavioral-cloning prefill/loss from `ExpertDriver` / `RaceDrivers` across all 12 `racing_many` circuits, annealed linearly to `0` over the first `20%` of the budget (cuts early crash loops dramatically).
2. **Higher-capacity normalized critics on cloud GPUs**: Pair `FastTD3` and `FlashSAC` with SimBa / residual MLP + `LayerNorm` + mild weight decay (`1e-4`), using distributional value heads on `TQC`/`FastTD3` to capture rare crash tails accurately.
3. **Beta policy head option**: Compare Beta-distributed bounded actions against squashed Gaussian (`tanh`) to eliminate gradient saturation at full throttle/full brake boundaries.
4. **Separate phase-2 tactical head**: Once driving safety passes acceptance gates, add discrete control outputs via `Cockpit` for ERS mode (`race`/`deploy`/`harvest`), brake bias/migration, and pit request.

### E. Cloud Infrastructure, Reproducibility, and Promotion Gates
- **Recommended cloud node**: `16 to 32` vCPU, `24 to 32 GB` RAM, `1x` L4, A10G, or RTX 4090 GPU. Runs `--processes 8` and `cars = 1024..2048` cleanly without hitting the laptop's `2 GB` free RAM ceiling (`RULES.md`).
- **Throughput target**: Keep simulator step rate `>= 100k` car-steps/s on CPU workers while GPU stays saturated on off-policy updates.
- **Fair experiment protocol**:
  - Freeze source tree under `runs/_frozenN`.
  - Use identical wall-clock budgets and step marks (`100k`, `250k`, `500k`, `1M`, `2M`), with `--seeds 0 1 2` per algorithm.
  - Evaluate all checkpoints on the 12 trained tracks and held-out `Silverstone` and `Suzuka` using `rl/evaluate.py` (now `PosixPath`-safe on Windows) and `rl/compare.py`.
  - Save only `latest.zip`, `best.zip`, `config.json`, `manifest.json`, and `progress.jsonl` per run folder (`RULES.md`).
- **Viewer promotion gates** (all required before replacing default `viewer/grand_prix.py` models):
  - Unseen-circuit crash rate (`Silverstone`, `Suzuka`): `< 10%` (down from `62% to 70%`).
  - Trained-circuit crash rate: `< 3%` (down from `27% to 28%`).
  - Flying lap ratio vs pole: `<= 1.03x`.
  - Contacts per car per minute: `< 0.30`.
