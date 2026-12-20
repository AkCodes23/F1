# Realism plan

Written 2026-12-19. Goal: a simulated F1 car and race close enough to reality that what the AI learns
means something, checked against real data at every step.

## Rules for every step

1. **One reference era.** Car, lap times and speed traces all come from the 2022-2025 rules (798-800 kg,
   ground effect). Earlier work used 2019-2020 pole times; those stay attached to the old simple car only.
2. **Tune on some circuits, judge on others.** Car numbers that are not public are fitted on four circuits
   (Spielberg, Monza, Budapest, Sakhir). The other twelve are the test and are never used for fitting.
3. **Nothing invented.** A value is measured, published, fitted or estimated, and the code says which. A
   telemetry channel without physics behind it stays empty.
4. **The old simple car keeps working, unchanged.** A recorded test guards it, so earlier drivers and
   comparisons stay valid.
5. **Speed is a feature.** Learning needs tens of millions of steps. Target: at least 25,000 car-steps
   per second on one thread with the full car (the simple car reaches about 70,000).
6. **One effect at a time.** Each effect can be switched off, and is accepted only when its check passes.

## What is real today, and what is missing

| Area | Today | Why it matters to the AI |
|---|---|---|
| Car dynamics | One grip limit, no sliding | It never learns to balance or catch a car |
| Tyres, brakes, fuel, ERS | None | No reason to save or manage anything |
| Track | Flat, 2020 layouts on three circuits | Braking points are wrong where the road climbs or falls |
| Track limits | Centre of the car beyond the edge ends the run | Kerbs cannot be used as real drivers use them |
| Other cars | None | No racing, slipstream or defending |
| Weather | None | Grip is always the same |

## Phases

### A. Car dynamics (first: everything else builds on it)
- Sideways velocity and rotation as real states, front and rear axles, Pacejka tyre curve, combined
  braking and cornering, grip that falls with load, weight transfer in both directions.
- Downforce and drag with speed, front/rear aero balance, DRS in the real zones.
- 8 gears, engine power curve, brake balance, 800 kg plus fuel.
- Brake bias as a driver control (a few % forward/back per corner), not only a fixed setting.
- Suspension, first version: heave and pitch only, because ground effect (C2 item 1) cannot work without
  ride height. Roll waits until left and right wheels are split (see Known limits).
- **Accepted when:** 0-100, 0-200 and 300-0 km/h figures are in the published range; energy is never
  created; no invalid numbers from any start; lap time on a computed racing line within 3% of the real
  fastest lap on the fitted circuits and within 5% on the other twelve; top and minimum corner speeds
  within 5% on average.
- **Risk:** F1 tyre data is secret. The curve shape is real, the coefficients are fitted.

### B. Track
- Current layouts of 23 circuits, elevation, banking, DRS zones.
- Kerbs and run-off with their own grip, the real track-limits rule (all four wheels off), walls.
- Kerb height profiles and a bump map along the lap, so suspension has something to react to. Kerb
  strikes (a vertical hit that unloads the tyres) come with suspension roll in phase C2.
- 22-car grid with 8 m spacing and a pit lane with 11 boxes. Circuits are already real size, so a full
  field fits without enlarging them.
- **Accepted when:** lengths are within 0.5% of official, the real driven line fits inside the edges, and
  height ranges match published figures.

### C. Things that change during a run
- Tyre temperature, wear, pressure and compounds; brake disc temperature; fuel use and mass; ERS charge,
  deployment and harvesting limits; engine temperature.
- Five compounds: soft, medium, hard (slick, differing in grip, working window and wear) and inter, wet
  (tread, only fast on a wet track). Warm-up from cold, wear, and graining as a temporary grip loss when
  the surface is too cold and sliding. Graining is the weakest-documented of these: its numbers are
  estimates and the code says so.
- Power-unit modes as a driver choice (more power for more fuel and engine temperature) and brake-by-wire:
  the rear brakes share braking with ERS harvesting, so harvest changes rear stability. Both act through
  values this phase already models; they add little cost once ERS exists.
- **Accepted when:** temperatures sit in the published working range over a real lap's speed trace, stint
  lengths and time loss per lap are in the published range, and energy and fuel add up.
- Fills the telemetry channels that are empty today.

### C2. Other simulations, in order of value
| Priority | Simulation | Effect on driving |
|---|---|---|
| 1 | Ride height and ground effect, with floor stall | Downforce depends on speed and load; bottoming over bumps; downforce drops sharply when the floor runs too low |
| 2 | Aero balance change when braking | Rear goes light on entry, the main cause of spins |
| 3 | Air temperature, pressure, altitude | Mexico and Spielberg have less downforce and drag |
| 4 | Track temperature, rubbered-in racing line, marbles off-line | Grip rises through a session on the line and falls off it, so leaving the line to pass costs grip |
| 5 | Wind, with direction and gusts | Each corner sees a different headwind or crosswind; gusts make braking points vary lap to lap |
| 6 | Rain, drying line and wet grip that varies along and across the track | Different lines and braking; tyre choice depends on where the track is dry; needs inters and wets |
| 7 | Suspension roll and kerb strikes | Kerb use has a cost; needs left and right wheels split first |
| 8 | Differential and brake migration settings | Setup choices, after the car itself is trusted |
| 9 | Porpoising | Floor stall oscillating at speed. Teams largely removed it by 2023, so it is optional and switched off by default in the 2022-2025 reference car |
| 10 | Damage | Only matters once cars race each other |

Grip from rubber, marbles and water is one shared grip map along and across the track, so items 4 and 6
are built once, not twice.

### D. Racing
- 22 cars per race, contact, slipstream and dirty air, race order, flags and penalties, then pit strategy.
- Learning in stages: alone, then in traffic with fixed drivers, then against copies of itself.
- **Accepted when:** momentum is conserved in contact, following costs a published share of downforce, and
  a trained driver overtakes a slower one without contact in most attempts.
- **Risk:** racing needs far more training than one laptop gives comfortably.

### D2. Race weekend
- Pit strategy as a separate, slower decision-maker (when to pit, which compound) on top of the driving
  agent, not inside it. Driving decides 50 times a second; strategy decides about once a lap. Mixing them
  in one network makes both harder to learn. Needs C tyres and B pit lane first.
- Qualifying (Q1/Q2/Q3 knockout setting the grid), parc fermé (setup locked from qualifying to the race)
  and the points system. These are rules, not physics: cheap, and they only matter once there are
  setups (C2 item 8) and races (D).
- **Accepted when:** the strategy choice for a dry race matches the published one- or two-stop window of
  the real race within a few laps.

### E. Checking and learning quality (runs through every phase)
- Real speed traces from OpenF1 (2023-2025). FastF1 is not used: its data source now needs an F1 TV
  account. The corner-by-corner check asked for is done on OpenF1 data, which has the same channels.
- Comparison report, corner by corner: lap time, speed trace, gears, braking point, minimum speed and
  exit speed for every corner, with the worst corners listed first.
- Driver inputs: throttle and brake are compared with real telemetry. Steering cannot be: no public
  source records the steering angle, and onboard video gives only a rough wheel angle by eye. Steering is
  checked indirectly, through the line taken and the minimum speed.
- Randomised car and track conditions in training, so drivers do not depend on one exact car.
- More training circuits and a longer view ahead, because drivers trained on 10 circuits finished only 1
  of 6 attempts on unseen ones.
- Learning from real laps is optional. Real traces have speed, throttle and brake but no steering angle.

### F. What you see
- Racing line on the track, ideal and driven, coloured by speed or braking.
- Braking points: distance boards, the ideal point and where each driver really braked.
- Kerb, elevation and tyre-smoke visuals as the physics behind them arrives.
- Godot viewer reading the same simulator, if its first version proves better than the current window.
- Replays: the simulator records every car's state each step to a file, and any viewer plays it back.
  This comes first because it also helps debugging and does not depend on Godot.
- In Godot: TV-style cameras (trackside, onboard, helicopter) and a live timing tower with gaps and tyres.
- Car colours per team, as generic designs. Real team liveries and sponsor logos are trademarks: fine on a
  private machine, not in anything shared or published.

## Order of work

```
A car ──► check against real laps ──► join C ──► C2 items 1-3 ──► retrain and compare
B track data ──► kerbs, run-off, limits ──┘                         │
D parts (grid, contact, slipstream) ────────────────────────────────┴──► racing
F racing line and braking points (needs only A's ideal lap) ──► Godot
                                                                      replays first, then cameras, timing
C tyres + B pit lane + D racing ──► D2 strategy, qualifying, points
```

Speed budget: every effect above costs car-steps per second. Each one is measured on its own, and the
full car must still reach 25,000 per second. If it does not, the costliest effects run only in final
evaluation, not in training.

## Known limits
- Two wheels per side are combined in the first version, so left and right tyres are not told apart.
- Widths of the new circuits are estimates; nobody publishes them point by point.
- One laptop with 16 GB of memory: long trainings run one batch at a time.
