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
- **Overtaking and defense.** Held passes pay `0.5` (`1.5` under `--race-focus`) to the passing car and deduct the same from the overtaken car. A place won by running into the other car counts for neither.
- **Wear and contact penalties.** Tyres cost `24.0` per full stint life. Off-track running costs `0.1` per step. Contact costs `0.6` for the car that is to blame and a third of that for the other one; in a racing incident each pays two thirds.
- **Blame.** `src/f1sim/rl/blame.py` decides by the FIA's Driving Standards Guidelines of February 2026: room on the inside for a car whose front axle is beside the other's mirror and that did not dive in, room on the outside only for a car that is ahead, no crowding on a straight, no moving across the nose of a car behind. It looks at the moment of contact only, where real stewards see the whole story.

### What a driver knows (`--extras aware`)

With `aware`, a driver is told 83 more numbers (`src/f1sim/race/awareness.py`): temperature, wear and age of its tyres, brake temperature, downforce lost in dirty air, the next braking point, position and laps left, DRS, the cars around it, kerbs, orders from the pit wall, blue flags, and how it compares with its rivals in the coming corners. It also feels how much grip each axle has beyond what tyres, road and weather explain, but only from tyres that work hard; and it knows the temperature of air and road, and how long a switch it has just moved will stay where it is. The last 14 tell it what is broken on its car, how often it was over the track limits, which penalties it and its neighbours still have to serve, which of them is its team-mate, and whether the one move that defends is used up. For a car alone the numbers about rivals are 0. In a real race `src/f1sim/race/briefing.py` fills them from the race itself, with more at stake for a car in the points than for one behind them.

Runs alone then begin in different ways (`src/f1sim/rl/tales.py`): ordinary runs, cold, overheated or worn tyres (150 s, because a tyre needs about that long to change), a practice lap, and starts in trouble, sideways or half off the road. The wind blows at up to 4 m/s, twice the strongest mean of a real race in our data. One day in twenty is wet, but none while the rule driver teaches the Apprentice, because it goes off on some wet days itself. The road has 25 to 55 C.

In races, half of the rule-driven rivals attack (`src/f1sim/rl/attacker.py`): they leave the racing line to pass. The race exam has none, so that marks stay comparable.

Other cars and flags are known 0.3 s late (`src/f1sim/race/reaction.py`), as people need that long to react. A car is seen where it would be had it gone on as it did then, so only a change, such as braking early, is a surprise. A driver feels its own car at once. Races do the same.

### Planned situations (`--mix race | day | craft`)

Some things are too rare to learn from ordinary races. With a mix, part of the driving time begins in one of 15 planned situations (`src/f1sim/rl/moments.py`), and the rest stays as above:

| Mix | Adds |
| --- | --- |
| `race` | traffic, attack, side by side into a corner, a pass out of the slipstream of a car that keeps to one side, a grid start on cold tyres, a team order, and a little of being lapped |
| `day` | leaving the pits, a stopped car, a restart, more of being lapped, a slow zone, coming back onto the road |
| `craft` | when to push and when to save, a flying lap, when to fight and when to let a quicker car go |

Each start is built so that a crash is never already certain: a car that has to brake has the room for it. Drivers pay for holding up a leader under blue flags, and wear costs more or less with the order from the pit wall. These prices are estimates. Races in training have five cars, except on the circuits given with `--full-grids`: there every race is a start with all 16 cars, and a learner drives each of them. The course does this on Monza and Budapest from its second stage on. A stopped car brings a double yellow flag from 300 m before it, with the speed limit that races use: for half of the starts the flag is out already, for the others it comes after 1 to 4 s. Going round the stopped car is allowed, overtaking the others is not.

With a mix, a rival of the rules also makes a mistake in 8% of the corners (`src/f1sim/rl/mistakes.py`): it brakes too late, is too careful, or is late on the throttle. Exams and drills have none. With `--extras past`, half of the rivals are older versions of the learner: the one that the stage began with and the last three that became the best. The course does both from its second stage on.

With a mix, a race also has what is paid only after a run has ended, at prices that are estimates unless measured:

| What | Price |
| --- | --- |
| Fuel, for a car told that it has too little | 10 a kg at 5% short. Lifting early costs the rule driver 3 to 7 s a kg at Monza and Spielberg, and 13 or more at Monaco (measured) |
| Battery | 3 for a full charge, both ways. Spending it was worth 2.4 s a charge at Monaco (measured) |
| Broken parts | 2 for a whole wing or a flat tyre, a third of it for a car that is not to blame. Contact breaks cars as in a race, and one run in ten begins with something broken |
| Track limits | little for the first three times, then 0.5 for each, which is 5 s. Who mainly causes a collision that harms another car has 10 s more to serve |
| A place against a car with 5 s more or less to serve | a fifth of a place |
| Defending | 0.5 for a second move, or for any move under braking, with a car less than 1 s behind |
| Coming back onto the road | 0.05 a step while a car behind has to brake hard |
| Team-mates | twice the price of contact; holding one up after 10 s when told to let it by; a place against one that is not to be passed is worth nothing |

Aggression changes what a place is worth, and care for the tyres what wear costs. The other traits of a driver are shown but change nothing yet. Exams and drills have no damage from contact, so their marks stay comparable. What breaks by chance, or by the kerbs of a whole race, is left out.

Traffic that steps aside when lapped and a restart without DRS are not built.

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

Every algorithm receives the same tuning budget (15 minutes) and the same final training budget (40 minutes of wall-clock time) enforced by `Budget` in `src/f1sim/rl/train.py`. Runs with cars alone also take an exam at `100_000`, `250_000`, and `500_000` steps, so you can compare progress at equal sample counts. Racing runs do not, because they pass those marks within seconds.

The time of the exams is not counted in the budget.

`Silverstone` and `Suzuka` are strictly held out from every training set. They measure how well a model generalises to circuits it never saw during training.

## How a racing driver is judged

**During training** (`src/f1sim/rl/exam.py`), every exam has 384 fixed starts of a minute among other cars and four laps alone on each circuit. A version that looks best races again from other starts, and has to be better by the mean of both, before it replaces `best.zip`. The best of many noisy marks would otherwise be partly luck.

The score is pace against the real pole lap, minus the share of cars that go off, minus `0.1` for each contact per car and minute, plus a little for passes. With `--most-contacts MARK`, any version with fewer contacts than the mark beats any with more. Among those under the mark, the drills named with `--skills` count for most: the course asks for the skills that each stage teaches. With `--steady`, no version from the first tenth of the time can be the best, so that a stage cannot end with the driver it began with. `manifest.json` says under `learned` whether the best version beats the start.

**Afterwards**, `f1sim-evaluate` uses 2,000 other starts. With `--drills` it puts the driver into 21 single moments (`src/f1sim/rl/drills.py`) and shows the rule driver's result from the same starts beside it: worn tyres, attack, side by side into a corner, joining at pit-lane speed, meeting a car that joins, a stopped car, a restart, a grid start with 16 cars, defending against a quicker car, letting a leader past, a slow zone, coming back onto the road, cold tyres, overheated tyres, a car with 8% less or 8% more grip than the driver is told, a pass out of the slipstream, letting a team-mate by, a broken front wing, saving tyres against pushing, and coming up to a much slower car. From defending to coming back onto the road they need `--extras flags aware` to mean anything: without them the driver is not told, and the rival does not attack.

**The health log.** Every exam also writes to `progress.jsonl` how long the gradient is, what the critic expects, how many of its values are near its limit, how much the driver explores, how runs of each kind of start ended, and figures that are only told and never judged: near misses (under 0.5 m without contact in the next 2 s), steering changes, tyre wear, and each circuit by itself. If a weight stops being a number, the run ends with `broken.json` and counts as a failed seed (`src/f1sim/rl/health.py`).

**Several seeds.** `python -m f1sim.rl.judge STAGE` takes all finished runs of a stage through the same exam and drills. It calls one algorithm better only when each has three seeds and every run of the one is ahead of every run of the other.

## Common commands

```bash
# Fast single-car run
uv run f1sim-train --algo fasttd3 --car f1-2025 --tracks Spielberg --minutes 40 --name my_fasttd3

# Multi-car racing run with all current opt-in training upgrades
uv run f1sim-train --algo fasttd3 --racing --upgraded --randomise --race-focus --decay \
  --car f1-2025-calibrated --tracks Spielberg Monza Sakhir Budapest --minutes 40 --name racing_fasttd3

# Go on with a run that was cut short
uv run f1sim-train --resume racing_fasttd3

# A next stage on the driver of an earlier run, with the racing fully grown sooner
uv run f1sim-train --algo fasttd3 --racing --upgraded --car f1-2025-calibrated --tracks Spielberg Monza Sakhir Budapest \
  --start-from runs/racing_fasttd3/best.zip --grow 0.15 1 --name racing_fasttd3_next

# Before the course: is it better to look 10 s ahead than 5 s? Two algorithms, three seeds, 3/8 of the steps of a stage
uv run python -m f1sim.rl.course --trial

# The whole course: four algorithms, three seeds, one stage after the other. Start it again after any interruption.
# It refuses to start until the car is final (READY in course.py), and stops when two runs end for the same reason.
uv run python -m f1sim.rl.course

# Many computers side by side, one run each. The run is kept in the shared folder every 4 minutes and its replay memory every 15.
# After a cut, the same command goes on with it, on that computer at once and on any other one after 15 minutes.
uv run python -m f1sim.rl.course --keep-in /shared/runs --only drive_ppo_s1
uv run python -m f1sim.rl.course --stages drive      # only the first stage

# How fast is this computer? No training
uv run python -m f1sim.rl.speed --algos ppo fasttd3 --device cpu cuda
uv run python -m f1sim.rl.speed --course      # as the course trains; also says how much of the graphics card it takes

# Evaluate any checkpoint on trained and held-out circuits
uv run f1sim-evaluate runs/racing_fasttd3/best.zip --tracks Spielberg Monza Silverstone Suzuka

# Multi-seed experiments and comparison reports
uv run f1sim-tune racing_many --seeds 0 1 2
uv run python -m f1sim.rl.compare many_circuits realistic_car   # cars alone
uv run python -m f1sim.rl.judge racing_many                     # races
uv run python -m f1sim.rl.judge drive --on checking             # on Imola, Jeddah and Lusail, where nobody trained
uv run python -m f1sim.rl.judge drive --latest                  # the last versions instead of the best ones
uv run python -m f1sim.rl.judge craft --on unseen               # Silverstone and Suzuka: once, at the very end
uv run f1sim-evaluate runs/racing_many_ppo/best.zip --drills
```

### Opt-in training flags

| Flag | What it enables |
| --- | --- |
| `--upgraded` | `RunningNorm` inside networks, `LayerNorm` critics, and 3-step returns (`src/f1sim/rl/upgrades.py`). |
| `--randomise` | Per-episode grip `[0.90, 1.10]` and drag `[0.95, 1.05]` variation. |
| `--race-focus` | Higher pass reward (`1.5`), slipstream and wheel-to-wheel bonuses, pedal-jerk penalty, and tighter grid starts. |
| `--decay` | Learning-rate decay across the wall-clock budget. |
| `--steady` | The learning rate of every algorithm falls to 5%, and the driver that is examined and kept is the mean of its latest versions (`average.py`). |
| `--gamma 0.995` | Looks about 10 s ahead instead of 5 s. |
| `--least-spread 0.1` | With `--upgraded`: an input that hardly ever moved, such as a flag, is not blown up when it does. |
| `--bundle` | The three above in one. Their effect on driving has not been tested yet, so try it against a run without. |
| `--keep-lessons 1` | Apprentice only: what the rule driver taught goes on counting, less and less until half of the time. Not tested yet. |
| `--extras weather flags` | Adds weather variation and race-control flag responses inside `Cockpit`. |
| `--full-grids Monza Budapest` | All 16 cars start every race on these circuits. |
| `--mix race` | Planned situations, see above. |
| `--steps N` | The run ends after N steps of all cars together, however long that takes. Learning rates, situations and exams follow the steps as well, so a slow computer gives the same kind of driver as a quick one. The course does this, with the numbers in `STEPS` of `course.py`: equal hours for every algorithm, measured once on one kind of computer. `course --by-clock` goes back to 40 minutes a run. |
| `--keep-in FOLDER` | Keeps the whole run in a shared folder (`src/f1sim/rl/keep.py`), as two copies in turn, so that one is always complete. With `--resume NAME` it goes on from there. `manifest.json` says under `taken_over` at which steps that happened and whether the replay memory was there. |
| `--company 0.2` | With `--mix`: at least this share of the time among other cars, also while racing pays nothing yet. The first stage of the course uses it, so that no input is new to a driver later. |
| `--skills attack defend` | With `--most-contacts`: the drills that choose the best version. |
| `--extras aware` | 83 more inputs and the kinds of start described above. |


**Without a graphics card.** On processors that multiply matrices of 16-bit floats (AMX), PPO, Apprentice, FastTD3, FlashSAC and CrossQ use that by themselves. With 12 circuits on 4 such processors, steps a second: PPO 11,300, Apprentice 11,900, CrossQ 5,200, SAC 3,800, FlashSAC 3,750, FastTD3 3,650, TQC 3,500. Without these units FastTD3 and FlashSAC take two to three times as long. The driver that is saved and examined always answers in full precision. On Linux, set `MALLOC_MMAP_THRESHOLD_=4000000000 MALLOC_TRIM_THRESHOLD_=8000000000 MALLOC_TOP_PAD_=500000000`, or large blocks of memory go back to the system and are asked for again at every step; the course sets them for its runs.

## Saved run directory layout

Each run writes one folder under `runs/<name>/`:

- `best.zip` holds the highest-scoring checkpoint seen so far.
- `latest.zip` holds the most recent checkpoint.
- `latest_learner.pt` and `best_learner.pt` hold what learning goes on from: critics, optimisers and counters. The replay memory is not kept; it fills again within seconds.
- `latest_driver.npz` and `best_driver.npz` hold the same drivers for the processes that run the exams.
- `config.json` records algorithm, car model, track list, flags, seed, and hardware settings.
- `broken.json` exists only if the learner broke, and says why.
- `manifest.json` records evaluation laps, crash rate, passes, and contacts for `best` and `latest`.
- `progress.jsonl` appends time-series metrics for live plotting in `f1sim-live`.

On Windows, `f1sim.rl.evaluate.load_policy` passes inference-only `custom_objects` so Linux-trained SB3 checkpoints load without `PosixPath` warnings.

## Speed

Measured on an RTX 5050 Laptop with a Ryzen 9 8940HX, 4 circuits in 4 processes, simulated steps of all cars per second:

| Algorithm | Before | Now | Where the time goes now |
| --- | --- | --- | --- |
| PPO, 512 cars | under 14,800 (processor) | about 30,000 (graphics card) | 53% learning, 32% simulation |
| FastTD3, 1,024 cars | 17,100 | 26,500 | 94% learning |
| FlashSAC, 1,024 cars | 12,300 | about 15,000 | 94% learning |

On a graphics card every learning step is recorded once and repeated as one piece of work (`src/f1sim/rl/recorded.py`), because a step is thousands of tiny operations. `python -m f1sim.rl.speed --check` compares the weights with those of plain steps, and `--recorded off` times it without.

More circuits need more processes (`--processes`); there are never more processes than circuits. The processes of the simulation load no learning library, which takes them from about 1,000 to 170 to 216 MB of reserved memory each on Windows. An exam during training takes about 8 s with one circuit in each process.

`F1SIM_RECORDED=0` turns the recorded learning steps on the graphics card off, for a computer on which `speed --check` finds a difference.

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
