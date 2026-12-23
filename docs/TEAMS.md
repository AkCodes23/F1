# The eight teams and their weekend

`python -m f1sim.season new --file seasons/teams.json --teams`, then `next`. In code: `run_weekend(TeamSimulator(), ...)` (`race/team_weekend.py`),
or one race with `full_race(..., realism=GRAND_PRIX)`. Everything here is off by default: training and comparisons keep sixteen equal cars.
Marks: [R] rule or published, [M] measured, [P] physics, [F] fitted, [E] estimate. "Audi" is the Sauber of 2025.

## 1. How fast each car is (`car/team_cars.py`)

**Data.** All times of 23 qualifying sessions of 2025 [M] (formula1.com, *Results*, `formula1.com/en/results/2025/races`), and speed traces of 13 or 14 best laps
at 19 circuits (OpenF1; speeds only, never positions). Neither is in this repository.

**Method.** Segments were first put on one level (a driver who is out after Q1 did not get the better road of Q3). Then drag, downforce at low and at high speed,
and power of each team were fitted to the lap times and to the time lost in four ranges of speed, with what each of them is worth in this
simulator at that circuit. Engines are shared, so power is one number per maker [R]. 14 circuits were fitted and 8 kept aside (Suzuka, Jeddah,
Monaco, Silverstone, Zandvoort, Singapore, Mexico City, Lusail). Baku was dropped: rain and six red flags.

**Drivers** are separate: the car carries what the faster of the two did, and `drivers` holds the median gap of the other one. `form.py` adds only lap-to-lap
scatter with a mean of zero, so nothing counts twice. Teams with a car change of drivers in 2025 stand for their average.

**Check.** Mean gap to the fastest team, % of a lap, by the plan of the simulator (`speed_profile`), real against simulated:

| | RBR | MER | MCL | FER | AUD | WIL | AMR | ALP | mean error |
|---|---|---|---|---|---|---|---|---|---|
| fitted, 14 circuits, real | 0.29 | 0.30 | 0 | 0.51 | 0.87 | 0.73 | 0.79 | 0.82 | |
| simulated | 0.24 | 0.29 | 0 | 0.47 | 0.80 | 0.70 | 0.72 | 0.80 | 0.02 |
| **held out, 8 circuits, real** | 0.21 | 0.38 | 0 | 0.30 | 1.03 | 0.77 | 0.90 | 1.07 | |
| **simulated** | 0.31 | 0.45 | 0 | 0.60 | 0.90 | 0.83 | 0.83 | 0.96 | **0.11** |
| few slow corners (7), real | 0.16 | 0.28 | 0 | 0.58 | 1.06 | 0.74 | 0.78 | 0.89 | |
| simulated | 0.23 | 0.43 | 0 | 0.50 | 0.81 | 0.74 | 0.81 | 0.90 | 0.08 |
| medium (8), real | 0.29 | 0.47 | 0 | 0.40 | 0.96 | 0.85 | 0.87 | 0.94 | |
| simulated | 0.29 | 0.35 | 0 | 0.54 | 0.87 | 0.78 | 0.78 | 0.88 | 0.06 |
| many slow corners (7), real | 0.32 | 0.23 | 0 | 0.31 | 0.77 | 0.61 | 0.83 | 0.89 | |
| simulated | 0.29 | 0.25 | 0 | 0.50 | 0.82 | 0.72 | 0.69 | 0.78 | 0.08 |

The error is that of the gaps to the mean of the field. The three types are by the share of the lap time that depends on slow corners, and hold fitted and held-out circuits.

**What failed.** Which team is good at *which* circuit is not predicted. Over the held-out circuits the pattern correlates with the real one by -0.2 (fitted: 0.1),
and the error per circuit is 0.27% with the model and 0.20% with the mean of each team alone. The averages are right, a surprise at one circuit is
not explained. Ferrari is 0.3% too slow at the held-out circuits. The parts of the car are known less well than the sum: standard errors
are about 2 points of drag, 3 of downforce and 1 of power.

**What is left.** A car's weekends scatter by 0.30% (standard deviation), 0.17% of it shared by both cars [M]. Practice makes some of that (below); the rest is not modelled.

## 2. Practice and set-up (`race/practice.py`, `race/tyre_sets.py`)

Three sessions, one on a sprint weekend [R]. A team arrives with a belief about its wing level that is wrong by 0.2 levels [E]; both cars compare a bit more and a bit
less wing, with laps that scatter by 0.25% [M]. What is right is the level that teams really brought to the circuit [M] (`car/wings.py`); the plan
of the new driver (`sim/limit_plan.py`) says how much a wrong one costs: 0.3% per level squared at Spielberg, 0.2 at Monza, 0.5 at Budapest, 0.4 at Suzuka,
nearly the same for every team. (With the older plan it scattered from 0.23 to 0.79 between the teams at Monza.) Error left, wing levels (root mean square, 12 seeds):

| after sessions | 0 | 1 | 3 |
|---|---|---|---|
| Spielberg | 0.21 | 0.18 | 0.17 |
| Monza | 0.13 | 0.12 | 0.13 |
| Budapest | 0.21 | 0.14 | 0.12 |
| Suzuka | 0.21 | 0.16 | 0.14 |

At Monza three sessions teach nothing: a wing level costs too little there to be seen in laps that scatter this much.

Set-ups are fixed when qualifying begins (parc ferme [R]), and again after a sprint. Tyres: 13 dry sets, 12 with a sprint, and what goes back [R]; the race gets only the sets
that qualifying left. **Not chosen:** the balance. By the plan more front wing is always faster, since nothing in it says that the car gets nervous,
so a search would only find that. Public timing shows no larger scatter on sprint weekends either (p = 0.90), so the smaller amount of practice is not visible in reality.

## 3. Qualifying (`race/qualifying.py`, `race/session_control.py`)

Three segments, 16 to 12 to 8 cars (20 to 15 to 10 [R], scaled). Every car drives out, push and in laps on one road: rubber goes down, a car ahead gives a tow or dirty
air, a slow car is in the way or moves over where there is room, tyres are warmed on the way, each run takes a set, drivers scatter and make mistakes, a
stopped car brings a red flag. Fitted [F]: `COMMIT`, the grip that drivers keep back in each segment, because rubber alone gives less than a fifth of the real steps.

| % of a lap | P1-P8 | P1-P16 | Q1: P8 | Q1: P12 | Q1: P16 | Q1 to Q2 | Q2 to Q3 |
|---|---|---|---|---|---|---|---|
| real, 23 sessions, 16 cars [M] | 0.79 | 1.75 | 0.64 | 0.87 | 1.48 | -0.37 | -0.18 |
| simulated, mean of 6 | 1.01 | 3.14 | 1.21 | 1.65 | 2.95 | -0.26 | -0.38 |
| simulated, median of 6 | 1.00 | 2.51 | 1.18 | 1.54 | 2.26 | -0.24 | -0.50 |
| simulated at Spielberg | 0.80 | 1.74 | 0.71 | 0.89 | 1.33 | 0.08 | -0.29 |

Full length, seed 0, at Spielberg, Monza, Budapest, Silverstone, Suzuka and Catalunya (`tools/measure_qualifying.py`). Spielberg fits; over all six **the field is too far
apart**, a quarter too much at P8 and most of all at the tail: on 24% (Spielberg) to 38% (Budapest) of the laps a driver has to hold back for more than 1.5 s because of other cars, most of all on twisty circuits such as Budapest, where a slow car that
has moved over still counts as in the way. Real drivers get out of each other's way better. The best seat of each team, median gap to the fastest team:

| | RBR | MER | MCL | FER | AUD | WIL | AMR | ALP |
|---|---|---|---|---|---|---|---|---|
| real, 22 circuits | 0.26 | 0.33 | 0 | 0.43 | 0.93 | 0.74 | 0.83 | 0.91 |
| driven, 6 sessions | 0.50 | 0.62 | 0.00 | 0.20 | 0.75 | 1.10 | 1.10 | 1.11 |

Six sessions say little about one team: with the traffic a single gap has an error of some tenths. Section 1 is the check of the cars.

## 4. Start and restart (`race/procedure.py`, `race/trail.py`)

**Formation lap.** The cars leave the grid in order, warm tyres and brakes, and stop on their places; lights out is t = 0. At Spielberg the pole car then has 61/60 C at the
surface of its front/rear tyres and 424/299 C in the discs, instead of 70 C from the blankets and 400 C. Order kept, no practice starts, pole leads [R]
(FIA 2026 Section B, issue 04, B5.6; Article 44 of 2025 could not be read in full).

**Safety car.** Public timing of 18 races of 2025 [M]: a lap in the queue takes 1.5 race laps, one before the queue has formed 1.35; cars cross the line 1.2 to 1.7 s apart
in the queue and 0.15 to 0.5 s apart at a restart, with 16 to 19 cars within 4 to 9 s. Before, cars kept a *distance* and braked on the straight for a car
in the next bend, so the field never closed up (2,500 m after four laps, Spielberg, seed 0). Now they keep a *time*: about 1,200 m, and the leader bunches the field up
in the last half lap, to about 0.6 s between cars. That is still a little more than in reality.

**Rolling restart.** The leader sets the pace once the safety car goes in and picks where it goes [E]; nobody passes before the line [R]; DRS stays shut until a car has done one more
lap (2025 Sporting Regulations, issue 1, 22.1 c) [R]. After a red flag the start is a standing one, as before.

## End to end
Spielberg, full length, seed 2: qualifying 61 timed laps, race of 71 laps, 15 of 16 cars finished, 5,436 s, two or three stops each; 13 minutes of computing
on a shared processor. Shanghai with a sprint, full length, seed 2: 36 and 41 timed laps, a sprint of 18 laps and a race of 56 with all 16 cars at the flag
(two cars stopped in qualifying); 19 minutes. The teams' cars cost 1.5% of the speed of a step.

## Left out
Pit-lane starts, extra formation laps, a team that works for a tow, a second push lap on one set, weather that changes in qualifying, and cars that develop over the season.
