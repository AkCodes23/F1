# Changelog

Newest version first. Every upgrade has its own number, in the order in which it was made.

| Line | About | State |
| --- | --- | --- |
| [0.3.x](#03x-drivers-and-reinforcement-learning) | Drivers: the rule-based ones first, then reinforcement learning | `0.3.2`, training planned |
| [0.2.x](#02x-simulator-and-car) | Simulator and car: physics, race drivers, race window | Car frozen, `0.2.23` |
| [0.1.x](#01x-circuits-environment-and-basic-car) | Circuits, environment and basic car design | Finished, [archived](docs/archive/0.1.x/README.md) |

Every version from `0.2.0` on is a [published release](https://github.com/AkCodes23/F1/releases).

**Licence, 2026-12-23:** the project moved from the MIT License to the [PolyForm Noncommercial License 1.0.0](LICENSE), so commercial use needs permission from AkCodes23. Copies taken before that, `0.2.0` included, stay under MIT. Copyright notices name AkCodes23, and [CITATION.cff](CITATION.cff) says how to credit the work. Third-party material keeps its own terms ([list](THIRD_PARTY_LICENSES.md)).

## 0.3.x: drivers and reinforcement learning

Trained drivers race against the rule-based ones and are measured against them, so those come first.

### [0.3.2] - 2027-01-01: the leaders get past lapped cars again

Mends a fault that 0.3.0 brought in. Only the race drivers of `f1-2025-calibrated` and `f1-2026` changed.

#### Fixed
- A faster car stayed behind a lapped one that had already moved over for it, both at about 70% of the usual speed, often for more than a kilometre, and the cars behind queued up. Since 0.3.0 a driver on the racing line waits behind a car whose path comes back to his within 5 s, which is right for one that defends and wrong for one that lets him by. He now drives on past a car that makes way.

#### Checked
- The same 24 full races as for 0.3.1, seeds 6 and 7. The races of 0.3.2 ran on one machine and those of the older versions on others, which changes single races but should not favour a version.

| 24 full races | 0.2.23 | 0.3.0 | 0.3.1 | 0.3.2 |
| --- | --- | --- | --- | --- |
| Stretches of 600 m or more behind a lapped car, both far too slow | 5 | 97 | 123 | 15 |
| Changes of place on the road per 100 car-laps, median race (mean) | 0.37 (0.62) | 0.75 (0.96) | 0.81 (1.06) | 1.09 (1.02) |
| Cars out, for any reason | 15 | 5 | 1 | 0 |
| Time steps in contact, all cars | 1,553 | 976 | 534 | 390 |
| Cars that touched another one | 91 | 62 | 86 | 62 |
| Penalties and warnings | 189 | 86 | 47 | 38 |
| Safety cars | 6 | 2 | 1 | 0 |
| Finish time of the median car, mean of the races, s | 5,491 | 5,484 | 5,481 | 5,456 |

- Races are quicker than with 0.3.1: 17 of 24, 4 slower (Wilcoxon, p < 0.001), by 25 s on average, or 12 s without Melbourne, where a safety car no longer comes out.
- **More changes of place than 0.3.1 are not proven**: the median rose, the mean did not. The aim of 2.1 is still missed.
- The tests that use race drivers: 906 passed, 1 failed, the one about scenery at Zandvoort that fails in 0.2.23 too. The whole suite was not run again.
- 15 such stretches are left against 5 in 0.2.23, seven of them in Imola.

### [0.3.1] - 2027-01-01: fewer accidents that no driver would have

Car, tyres and circuits are unchanged, and `f1-2025` drives as before. Only race drivers and the end of the pit lane changed, on `f1-2025-calibrated` and `f1-2026`.

#### Fixed
- In 130R at Suzuka cars ran wide after a short brake. The driver turned the wheel to the limit of the front tyres while the brakes needed them, and the car shot outwards when the brakes let go. He now holds the wheel a little short of that limit. Cars more than 1 m off the road there: 19 of 624 passages before, none of 634 now. 0.2.23 had the fault too.
- A car that lost a tyre on its way into a bend turned in although it could not make it, and hit the car on the apex (Yas Marina, second lap of seed 2). If that is about to happen he now brakes in a straight line. 72 punctures in traffic: 3 cars out with the rule, 4 without it.
- Where the pit lane ends on a full straight, as in São Paulo, a car could stand still from 45 m/s at once when a queue came by, in the middle of the road. It now looks for a gap in the whole queue. 3 of 48 exits before, none of 141 now.
- In Melbourne (about 1,040 m) cars that braked with a free road ahead spun. Under braking a car comes to lie about 0.35 m outside its line, and there the line runs along the edge of the road beside a soft verge. The driver now aims that much further in while he brakes beside such a verge. Three starts driven for 700 s: nobody out; without the change two of them lost 3 and 2 cars. The fault was older, but cars held up in a queue did not reach that speed.
- The rule of 0.3.0 that lifts when a car is washed wide, and the one that reckons with the wind, read one value for the whole lap where the line begins just before the finish line, for instance at Yas Marina and Lusail. They now read the right place.

#### Checked
- 24 full races, each of 23 circuits once and Suzuka twice, with seeds 6 and 7, which were never used for tuning. All three versions of a race ran on one machine; where it had restarted in between, the opening laps came out identical. 0.3.1 was driven again after the Melbourne fix, which these races had led to, so for that one circuit they are not a fresh test.

| 24 full races | 0.2.23 | 0.3.0 | 0.3.1 |
| --- | --- | --- | --- |
| Changes of place on the road per 100 car-laps, median race (mean) | 0.37 (0.62) | 0.75 (0.96) | 0.81 (1.06) |
| Cars out, for any reason | 15 | 5 | 1 |
| Time steps in contact, all cars | 1,553 | 976 | 534 |
| Cars that touched another one | 91 | 62 | 86 |
| Penalties and warnings | 189 | 86 | 47 |
| Safety cars | 6 | 2 | 1 |
| Finish time of the median car, mean of the races, s | 5,491 | 5,484 | 5,481 |

- Against 0.2.23 passes went up in 15 races and fell in 7, more than chance would explain (Wilcoxon, p = 0.02).
- **Not proven: that 0.3.1 passes more, touches less or is quicker than 0.3.0.** Passes went up in 9 races and fell in 13. Fewer time steps in contact come from a few races, above all Suzuka with seed 6, and more cars touch. Fewer cars out and penalties fit the faults mended, but five cars against one are few.
- **The aim of 2.1 changes of place is still missed**; real races have 2.8.
- The one car that went out was leading in Melbourne. It drove close to a lapped car for a kilometre and a half, both much too slowly, and spun as it got past. That crawl is the fault mended in 0.3.2; why it then spun is not known.
- Whole test suite before the Melbourne fix: 3,369 passed, 2 failed, both about scenery at Zandvoort and failing in 0.2.23 too. After it the tests that use race drivers: 905 passed, one of the same two failed.
- 548 lappings of slower and damaged cars without a crash, in short tests before the full races.

### [0.3.0] - 2026-12-29: rule-based drivers that overtake

The frozen car, its tyres and the circuits are the same as in 0.2.23. Only the rule-based drivers of `f1-2025-calibrated` and `f1-2026` changed; `f1-2025` drives as before, step for step.

#### Changed
- Drivers get near enough to pass. Behind another car they braked as if it would stop at the corner; now they count on it driving on. They save the battery for the run at the car ahead, take that run in its slipstream, no longer count on dirty air beside it, and carry an attack on into the braking zone.
- In a bend the driver behind goes by the distance he sees. The metres along the middle of the road made two cars nose to tail inside a hairpin look 10 m apart, and most touches came from that.
- A driver on the racing line sees earlier that a car defending on the inside will come back to it, and one that is still coming over from the pits. Where two ways join, the car that is half a length behind lifts.

#### Fixed
- Drivers no longer run wide lap after lap in long bends. Their front tyres slid, heated up and lost up to a tenth of their grip within the corner, and they had planned with the grip felt on the straight. They now remember which corners cost them grip, and lift when the front slides wide. In Lusail with seed 5 there were 29 track limit warnings and penalties near 850 m before and none now.
- A driver with a puncture rolls down to a safe speed. He used to brake for it with all he had and could spin on the straight. Of 96 punctures on four circuits 7 ended in a spin and 8 with the car out before, 3 and 6 now.
- After an attack that failed, a car stays on its path through a mild braking zone too if that path is nearly as fast, instead of cutting back to the line as the bend begins.

#### Checked
- Whole test suite: 3,363 passed, 2 failed. Both are about scenery at Zandvoort and fail in 0.2.23 too.
- 20 full races against the same 20 of 0.2.23: twelve that were used while tuning (seeds 2 and 3) and eight with seed 5, which was not.

| Full races | 0.2.23, twelve | 0.3.0, twelve | 0.2.23, seed 5 | 0.3.0, seed 5 |
| --- | --- | --- | --- | --- |
| Changes of place on the road per 100 car-laps, median race | 0.56 | 1.26 | 0.06 | 0.60 |
| Cars out through driving, without breakdowns | 4 | 1 | 4 | 0 |
| Time steps in contact, all cars | 526 | 238 | 74 | 80 |
| Cars that touched another one | 39 | 41 | 6 | 18 |
| Penalties and warnings | 39 | 35 | 76 | 34 |

- **The aim is not reached.** Real races have 2.8 changes of place per 100 car-laps, the aim was 2.1. Passes went up in 14 races, stayed in 4 and fell in 2 (Catalunya and São Paulo with seed 2). With seed 5 more cars touch than before, briefly.
- **Known fault, mended in 0.3.2:** the leaders are held up behind lapped cars that have made way.
- The twelve races of 0.2.23 come from another machine, and a race differs from machine to machine; the eight with seed 5 ran on the same one.
- Not proven: what each change is worth on its own in full races, and any circuit outside these fifteen.
- `f1-2026` got the same rules, without a proven gain: two short races (8 laps, seed 5) had 23 changes of place against 35 in Monza and 53 against 51 in Sakhir, with as many cars out as before.

### Planned

- Fix the practice step of the rule-based driver (see the known gaps of 0.2.0) and measure every circuit again.
- Train all six active algorithms again. Their models learned an older car, and those from before 0.2.1 also learned stronger brakes.
- Train across 12 circuits, so that models drive on circuits they have never seen without falling back to rules.
- Better observations and rewards, and training in the cloud, as in [docs/CLOUD_RL_PLAN_2026-12-21.md](docs/CLOUD_RL_PLAN_2026-12-21.md).

RL work that was done before stays listed under the version in which it happened.

## 0.2.x: simulator and car

The car is frozen since 0.2.22. Fixes to the race window and to races can still come in this line; changes to the car wait until the training of 0.3.x is done.

### [0.2.23] - 2026-12-28: no more stops put off without end

The frozen car is the same as in 0.2.22. Only the pit wall changed.

#### Fixed
- Traffic puts off a tyre stop by five laps at most. The pit wall looked every lap for a gap in which the car would come out alone; when the gap stayed a few laps away, the car stayed out until its tyres were worn out. In São Paulo with seed 3 a car drove 60 laps on one set, never stopped and spun. It now stops twice and finishes, and the longest stint of that race is 36 laps. Five laps is an estimate.

#### Checked
- The 69 full races of 0.2.22 again, with the same seeds. Cars whose tyres passed 100% wear: 4 before, none now. Cars that never stopped: 1 before, none now. Longest stint: 95% of a race before, 66% now.
- 1,049 of 1,104 cars reached the flag, 95.0% (93.2%, 92.1% and 99.7% by seed), one more than before. One car is within chance; the fix does no harm there, it does not make races safer.
- 31 races are the same as before, stop for stop. In the others stops move for many cars, not only for those that waited, and cars finish 2 places from where they were on average.
- There are 4% more stops, 1.76 a car against 1.69. Finishing times over the changed races did not move by more than chance, but all three races in Jeddah became 28 to 51 s slower.

### [0.2.22] - 2026-12-28: the car is frozen

`f1-2025-calibrated` stays as it is from here on, so that every driver of 0.3.x trains on the same car. What it still gets wrong is on one page: [docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md).

#### Changed
- DRS opens for a car within a second at the detection lines that the FIA drew in 2025, on all 23 circuits. They lie 45 to 1,900 m before the zone; until now a line was assumed 150 m before each. `f1-2025` and `f1-2026` keep the old lines.

#### Fixed
- Race drivers plan with the air of the circuit. They counted on the downforce of sea level everywhere, so in Mexico City, where the air is a quarter thinner, the 16 cars of a race left the track 350 to 800 times. In a test of 6 laps it was 30 times before and once now.
- Behind another car, drivers brake with the grip its dirty air leaves them. Before, a car could drift wide while braking, put a wheel on the grass and spin alone: 10 times in 5 races at Imola and Melbourne, not once in 8 races now.
- A lapped car that makes way no longer slows down to a stop when the leader stays behind it; it keeps 70% of its planned speed. In one race each at Spielberg, Catalunya and Budapest cars stopped five times like that before, not once now. The price: a leader loses 0.35 to 0.65 s for each lapped car, 0.15 s or less before.
- A car that saves fuel and was held up before a corner drives on, where it used to roll to a stop.
- After an overtaking move a car goes back to its line in time before it brakes, or takes the bend where it is. Before, it could arrive there while braking, half a metre wide, and spin. In a test on twelve circuits one car spun in 23 of 1,871 such moves before and in 6 now, at Imola in 9 before and none now. In the full races with seed 2, Imola lost 6 of 16 cars before and 2 now.
- A race no longer ends in an error when a car asks for a pit stop in the very moment the safety car comes out.

#### Checked
- 69 full races, 23 circuits with three seeds each: 1,048 of 1,104 cars reached the flag, 94.9% (93.2%, 91.8% and 99.7% by seed). The aim was 92% with every seed; the second missed it by one car. 44 cars broke down, 12 went out through spins, punctures and contact. One seed breaks down the same car on nearly every circuit, so these are three draws of breakdowns, not 69.
- Realism report: 355 single figures lie within their limits, 339 in 0.2.7; 208 outside, 219 then. No figure over all circuits got worse by more than its measuring error. Ideal laps are 1.5% faster than real qualifying on average, on no circuit but Zandvoort (3.4%) by more than 3%.
- Close behind another car ours are 12 to 28 km/h faster at the fastest place of four circuits, real ones 14 to 27 km/h. So the car does not explain why it overtakes too rarely; that is work on the drivers (0.3.x).

### [0.2.21] - 2026-12-28: a sensitivity for the steering keys

#### Added
- `Z` makes the steering keys calmer and `X` sharper, in five steps, also while you drive. Step 3 is the steering of before. The choice is kept for the next race. A full change of direction takes about 0.8 s at step 1, 0.6 s at 2, 0.5 s at 3, 0.4 s at 4 and 0.3 s at 5.
- Only the speed of the wheel changes: a held key turns it equally far at every step, and the grip limits of the driving help stay. A program that drives with keys alone finished 5, 3, 6, 5 and 8 of 8 laps at steps 1 to 5, on four circuits; so few laps show no clear order, except that the sharpest step did best.

### [0.2.20] - 2026-12-28: car damage that follows the crash

#### Changed
- A hit on `f1-2025-calibrated` and `f1-2026` breaks the part that was touched: the front wing nose first, the suspension wheel to wheel, the floor between the wheels, the rear wing and diffuser from behind. Before, two cars that rubbed side by side lost a front wing and a floor.
- How much breaks grows with the energy the car has to absorb. Two cars share it, and a barrier gives way and takes some of it.
- Small damage costs little: about 0.2 s a lap with 15% of the front wing gone and 0.7 s with 25%. Before, 15% cost about 2 s. Teams reported 0.1 to 0.6 s for real cars that raced on with a damaged wing or floor.
- A car comes in for a new front wing only if the laps left pay for the stop. A planned stop changes it from 25% on.
- A contact can cut only the tyre that was touched, not both tyres of that end.
- The suspension wears out only from strikes harder than one whole 5 cm kerb. In Jeddah the racing line alone broke 7 of 16 cars in a full race.

#### Added
- A hard hit on a wheel bends its suspension, and a broken one ends the race. So does a lost rear wing. Contact could do neither before.

#### Known limits
- Nobody publishes at which speed a part breaks, so those speeds are estimates. The energy, the lap times of real damaged cars and what happened to 230 real cars after a collision guided them; they were not fitted.
- All barriers give way alike, a concrete wall as much as a stack of tyres. There is no debris on the road.
- Trained drivers have not met this damage: training still runs without any.

### [0.2.19] - 2026-12-28: tyre temperatures as on a real car

#### Changed
- The race screen shows the temperature inside each tyre, which moves by a few degrees a lap. Before, it showed the tread, which jumps by tens of degrees in every corner. The tread is still on the telemetry pages.
- The tyres of `f1-2025-calibrated` also heat up from inside by flexing. Until now all heat came through the tread, so the inside was always colder than the average tread; in real tyres it is warmer. Heat capacities are published ones, and heat flows are fitted to the tread temperatures measured on a real car over a lap of Catalunya. The typical error there fell from 35, 23, 23 and 13 C to 18, 9, 13 and 15 C (front left, front right, rear left, rear right).
- Front and rear tyres each have their own best temperature, 87 and 101 C. In the measured car the front treads run about 20 C colder than the rear ones.
- A slide heats the tread, and it cools again within seconds: after two seconds of sliding at Catalunya grip is back after about two more. Before, 5% of it was still missing five seconds later.
- Tyre wear and pit plans were fitted again to 20 real races. The error of the loss per lap fell from 0.019 to 0.017 s; 39 of 42 tyres are in the range over all ways to measure it (36 before), 31 in the narrower 95% range (35 before). The best plan has as many stops as most real cars made in 11 of 19 dry races (12 before).
- Practice gaps between compounds are judged on warm new tyres, as after a slow lap out of the pits.

#### Fixed
- Qualifying and sprint weekends stopped with an error since 0.2.18.
- At the start, a driver on cold tyres who asked for a little less throttle counted as lifting for the car ahead and launched too gently.

#### Added
- Telemetry: temperature inside each of the four tyres (`tyre_core_fl` and so on), also on the Wheels page.

#### Known limits
- In races, a C4 is still too little faster than a C3: 0.01 to 0.08 s where 0.3 to 0.7 were measured in Jeddah, Monza, Singapore and Yas Marina.
- Tyres warm up more slowly at Zandvoort and Baku than on real cars: the second lap costs a car alone 1.8 and 1.2 s, real fields 0.4 to 1.0 s.
- Slow corners: real cars turn about 15 m before their slowest place and drive out almost straight, our ideal line turns evenly around it, so it is 4 to 7% too fast at the slowest place and 1 to 3% too slow after it. Less traction while turning did not cure it ([docs/CALIBRATION.md](docs/CALIBRATION.md)).

### [0.2.18] - 2026-12-28: a crane for cars that are out, a shorter safety car, pit stops with a clock

#### Added
- A car that is out of the race no longer stays on the road for the others to drive through. A lorry comes up beside the road, its crane lifts the car over the barrier onto the bed, and it drives away. By the time the race stops counting the car as an obstacle, 10 s after it is out, it hangs above the others. The way it is done and its times are estimates.
- A panel for the stop of the car you follow or drive, as long as it is in the pit lane: how long it stands, how long it is in the lane, what is on every wheel and how long that wheel took, the old and the new tyres, and its place before and now. A line says what happens at this moment, such as "New wheels on", "Stuck nut, rear left", "Held, traffic in the lane" or how much of a penalty is left. The result stays for 6 s after the lane.
- A red and a green lamp over every box. Red while the car has to stay, green when it may go. The driver sees them from the cockpit. Their shape and place are estimates.
- The timing tower shows how long every car stood at its box, such as "BOX 2.3", while it is in the pit lane.

#### Changed
- The safety car waits at the pit exit until the leader is near, instead of driving on ahead for up to a lap. The leader then follows it for at least a lap and a half. In test races its period at Spielberg went from 4.9 laps to 3.0 (3.9 with lapped cars); Monza and Silverstone stay at 2 to 4. Real periods of 2023 to 2025 last 4 laps in the middle.
- The trackside view films a stop from a camera at the box. The replay of a stop (K) shows the new panel too.
- While you are in the pit lane the panel takes the place of your keys, since the car drives itself there.

#### Fixed
- Pit crews that had been at work stayed in the picture after a change of circuit.

Races without a safety car are the same as before. The crane and the pit stop pictures only read the race.

### [0.2.17] - 2026-12-28: every circuit has its own asphalt grip

#### Changed
- `f1-2025-calibrated` has a little more or less grip on each circuit (0.93 in Miami to 1.09 at Spielberg), fitted to the slowest speeds of real corners. Lap times were not used, and they now agree better: the errors of the 23 circuits spread by 0.8% instead of 1.7%, and one circuit instead of six misses the goal of 3%.
- Racing lines, tyre wear and pit plans were worked out again for the new grip. The best plan now has as many stops as most real cars made in 12 of 19 dry races, 9 before.
- Driven alone on new tyres, the car laps within 2% of the best real lap on 22 of 23 circuits.
- The pit wall no longer expects a softer tyre to last longer than a harder one.

#### Added
- `tools/fit_asphalt.py` fits the grip again after a change to the car or to a road.

#### Known limits
- Zandvoort's ideal lap stays 3.4% too fast, though its edges, height and banking are all measured. The cause is in the car or its line, not in the road.
- With this grip two cars that reach Monza's first chicane side by side touch at its apex more often (7 of 32 trials with two cars, 2 before). A rule for more room there was tried and taken out again, because full races showed no benefit that stands out from their scatter. It belongs to the work on the drivers (0.3.x).
- In Miami a car that leaves the pits does not see one that comes across the road from the far side. Nearly every full race there has such a contact, in earlier versions too, and it can cost both cars the race. This also belongs to 0.3.x.
- Monaco's driven lap is 2.7% too fast.
- The test driver with keys only finishes 34 of 36 laps on six circuits. It loses the car once at Monza and once in Budapest.
- Single corners are hardly met better. The number stands for all that a circuit has in common, not only for its asphalt.
- `f1-2026` does not use it: the pole laps of 2026 do not support it ([docs/CALIBRATION.md](docs/CALIBRATION.md)).

### [0.2.16] - 2026-12-28: a finer drawing of the car damage

#### Changed
- The car damage panel keeps its layout and colours, but the car is drawn with smooth edges and real shapes: wing elements, wishbones, sidepods, cockpit and tyres with grooves. Broken parts glow a little, so they are easier to see while driving.

### [0.2.15] - 2026-12-28: steering that builds up, and a car that turns under braking

#### Changed
- A steering key winds the wheel on bit by bit: it starts gently, builds up while you hold the key and comes back the same way. A change of direction at speed takes about 0.5 s. In 0.2.14 it took 0.25 to 0.30 s and felt like a jerk.

#### Fixed
- The car hardly turned with the brakes down: only about half of its cornering grip was left. Now it is about 70%, and more on warm tyres.

#### Known limits
- Turning costs braking. With a steering key held all the way, the stop from 310 to 100 km/h takes about 150 m instead of 126 m. In a straight line nothing changed.
- The test driver with keys only finished 11 of 14 laps, 12 before. It still fails both at Suzuka.

### [0.2.14] - 2026-12-28: a car that answers the keyboard, and a clearer race screen

#### Changed
- Driving with the keys: changing direction at 150 to 300 km/h takes 0.25 to 0.30 s instead of 0.55 s. A test driver that only has keys finished 12 of 14 laps on seven circuits, 8 before. The help still acts on what you ask of the car, never on the car.
- The timing tower is one narrow column, 264 instead of 648 units wide. A click on its heading changes it: interval, leader, last lap, best lap, laps and stops. While the cars wait for the lights it shows no gaps.
- The steering wheel turns while its display stays upright. It shows rev and flag lights, gear, speed, time to your best lap, lap, place, brake balance, battery, mode and DRS, all from the telemetry of the car.

#### Added
- A drawing of the car from above with every part in green, amber or red, and the worst faults in words. A flat tyre is named and marked there and on the tyre display.
- Penalties: a red mark beside the car on the tower until it is served, a message when you get one, and a line with the reason beside the steering wheel.
- Your keys on the right side of the screen, only while you drive. A key lights up while you hold it.

#### Fixed
- Braking from full speed: with a steering key down the brakes were nearly given up. From 310 to 100 km/h it now takes 128 m instead of 182 m; in a straight line it is 109 m, as before.
- The brake key did little while the throttle key was still held. Now the brake wins.
- After you take over a car, your brakes work after 0.15 s instead of 0.5 s.

#### Known limits
- The driver with keys only still failed both of its laps at Suzuka.

### [0.2.13] - 2026-12-28: a softer tyre is fastest when it is new

#### Changed
- Half of what a softer tyre gains now fades within its first laps, as in real races: there a step softer gains 0.22 s a lap from the third lap on, in practice up to 0.7 s on one lap. Before, both were alike. The gaps between tyres in the race now lie in the measured range for 16 of 22 pairs (12 before).
- Tyre wear of seven circuits and the pit plans of all were fitted again. The gaps between tyres in the plans are about half as large, so Miami, Austin and Suzuka become one-stop races, as they were in 2025.

#### Known limits
- On a single practice lap softer tyres now gain less than Pirelli reported (0.21 s off on average, 0.14 before). No setting fits practice and races together ([docs/CALIBRATION.md](docs/CALIBRATION.md)).
- Imola and Lusail become one-stop races too, though most cars stopped twice there.
- Checked and left alone: tyres after a pit stop (16 dry races) and rain tyres (lap times at which real teams changed from intermediates to slicks).

### [0.2.12] - 2026-12-28: Zandvoort banked as it was surveyed

#### Changed
- Height and banking of Zandvoort come from a laser survey of 0.5 m. The last bend has 17 degrees and turn 3 about 10 on average. A third of the lap is banked by more than an ordinary road; before, only those two bends were.

#### Fixed
- Tyre wear and pit plans took no account of banking: the tyres were charged with force that the road carries. Zandvoort, Yas Marina and Jeddah were fitted again. At Zandvoort the wear of all three tyres and both pace gaps between them now lie in the range measured in the real race.
- The drawn pit lane lies in the plane of a banked road, where the cars are. At the pit exit of Zandvoort it lay up to 1.24 m too high; the survey puts the real one within 0.2 m of the new height over most of its length.

#### Known limits
- With the measured road the car's ideal lap of Zandvoort is 3.4% faster than the real one, so it misses the goal of 3%. The car is too fast in corners, as at Miami ([docs/CALIBRATION.md](docs/CALIBRATION.md)).
- Austin's surveyed banking (up to 3 degrees) is not used: the older car `f1-2025` spins with it. Silverstone's survey could not be downloaded.

### [0.2.11] - 2026-12-28: road edges of Miami and Zandvoort measured from the air

#### Changed
- The road edges of Zandvoort (98% of the lap) and Miami (76%) follow the painted lines on aerial photos. Both had one width from a map almost all round. Zandvoort is 9 to 15 m wide (was 10), Miami 12 to 16 m (was 12, 15 at the start). Run-off areas, tyre wear and pit plans of both were made again.

#### Added
- `tools/measure_edges.py` finds the edges on a photo, `tools/make_tyre_plans.py --circuit` makes the pit plans of single circuits.

#### Fixed
- A car without the corrected effects (`f1-2025`) ran up to 1.5 m off the road after the pit exit of Miami. Where its racing line leads towards an edge it now moves over gently, as the calibrated car does everywhere.
- The drawn asphalt after a pit entry reaches as far as a car that comes in from the edge of the road.

#### Known limits
- The wider roads show that the car is too fast there: the ideal lap of Miami is 3.6% faster than the real one (2.3% before) and that of Zandvoort 1.6% (0.9% slower before). The narrow roads had hidden this. The cause is the car's speed in slow corners, which is still open ([docs/CALIBRATION.md](docs/CALIBRATION.md)).

### [0.2.10] - 2026-12-23: a slipstream that reaches as far as in real races

#### Changed
- The tow behind `f1-2025-calibrated` and `f1-2026` was an estimate that ended 150 m behind a car. It now follows speeds measured in 70 races of 2023 to 2025: weaker close up (10% less drag at 10 m, before 18%) and much longer (2% at 200 m, before nothing). Speed gained on a fast straight without DRS, 0.9, 1.35, 2.25 and 3.5 s behind: 2.2, 1.9, 1.3 and 0.9 km/h, real cars 2.2, 2.3, 1.2 and 0.9 ([docs/CALIBRATION.md](docs/CALIBRATION.md)).
- Beyond about 60 m a car loses a little downforce too, as much as it saves drag. Closer, the published dirty-air figures stay.
- Brakes behind another car cool as before at 10 m; their share was set again for the new tow.

#### Fixed
- A tailwind or thin air counted as another car's wake for the brakes, which then cooled less on an empty road.

`f1-2025`, on which drivers were trained, keeps the old slipstream.

### [0.2.9] - 2026-12-23: rain tyres that take over when Pirelli says

#### Changed
- Intermediate and wet tyres of `f1-2025-calibrated` and `f1-2026` hold about 3% more. They were fitted on the older `f1-2025`. On the calibrated car intermediates now beat slicks once laps are 111% of a dry one (before: 113.5%), and full wets beat intermediates at 118% (before: 120%), mean of eight circuits. Pirelli says 110 to 112% and 118%. Dry tyres and `f1-2025` are unchanged ([docs/CALIBRATION.md](docs/CALIBRATION.md)).

#### Added
- A test that holds the calibrated car to those two figures.
- A best temperature of its own for every dry tyre was tried and rejected: tyre life and pace then fit real races worse ([docs/CALIBRATION.md](docs/CALIBRATION.md)).

### [0.2.8] - 2026-12-23: five more effects in races

#### Added
- Races of `f1-2025-calibrated` and `f1-2026` have five effects that were finished but off: grip that differs left and right turns the car, hot air from the car ahead reaches the engine, brakes cool less behind another car, fuel moves the weight, and damage on one side pulls. Their sizes are estimates. A clean lap changes by 0.05 s at most.
- Slow corners measured against up to 14 real cars per circuit, and two explanations tried and rejected ([docs/CALIBRATION.md](docs/CALIBRATION.md)). The car takes them 7 to 9% too fast below 130 km/h, which stays a known limit.

#### Fixed
- Grip that differs left and right turned the car at the lightest touch of a pedal. Now it does so only once a tyre slides.

#### Removed
- `--split-yaw` and `--dirty-air-heating` of the race window: races have both.

Body roll over kerbs and wheels that lock stay off; [docs/FEATURES.md](docs/FEATURES.md) says why.

### [0.2.7] - 2026-12-23: real corner exits in the realism report

#### Changed
- `python -m f1sim.realism` judges driving out of corners by the laps of up to 14 real cars per circuit, as it does braking since 0.2.1. One lap has about three samples in such an exit, so its figures get no verdict any more.
- The car stays as it is: over 64 exits from 120 to 160 km/h the median error is 0%, over 84 from 160 to 220 km/h it is 2% too quick. A few exits stay far off (Suzuka, Singapore, Sao Paulo).

### [0.2.6] - 2026-12-23: room for two cars in Monza's first chicane

#### Fixed
- Two cars that reached the first chicane of Monza level brushed wheels at its apex. A car at the edge of the road could not give way any further and the other one did not know. Now the other car gives what is missing (`race/room.py`). In two-car trials 0 of 6 touch, before it was 3 of 5.

### [0.2.5] - 2026-12-23: the car of 2026 races

#### Added
- Races of 16 cars of 2026, in the window with `python -m f1sim.viewer.grand_prix --car f1-2026 --cars 16`: weather, pit stops, damage, safety cars, tyres and fuel as for the corrected car. There are no battery modes for a person who drives it yet.

#### Fixed
- Cars of 2026 spun in slow corners from the second lap on. Their motor does most of the rear braking and leaves the rear discs cold, and the model counted that as weak rear brakes. 78 of 80 cars now finish races of 6 to 8 laps at Spielberg, Monza and Budapest. In a trial before the fix all 8 cars went out.
- The rule-based driver practises the car of 2026 with everything that a race simulates. The first race at a circuit takes a few minutes longer for that.
- The car of 2026 no longer recharges on the straights with charge to spare: its battery works at about 30 to 60% instead of 70 to 80%.

### [0.2.4] - 2026-12-23: driving with keys and gamepad

#### Added
- Driving help for a person with keys or a gamepad (`J`: standard, expert or off, `viewer/driving_help.py`). Standard keeps throttle, brakes and steering within the grip of the tyres and catches small slides. The car and the other drivers are unchanged.
- `Enter` pauses a race.

#### Changed
- `G` hands a rolling car over softly: its driver keeps it until your first key and then lets go within half a second. The view moves behind the car if it was a television one.
- While you drive, `R` and `Esc` have to be pressed twice, and `Tab`, `Q`, `,` and `.` do nothing.
- Windows wider than 16:9 show more at the sides from behind and on board a car. They used to cut off the top of the picture.
- Key hints and answers stand beside the standings instead of on them, and the hint names the battery key.
- A 44 s film with sound of a fight for fifth place at Monza in the README, ray-traced from a simulated race. It replaces the film of 0.2.0.
- New race-window pictures in the README with timing tower, track map, steering wheel and four telemetry pages.

#### Fixed
- An attack no longer changes the battery mode that you chose with `E`, and a car taken over in the middle of one does not stay at full power.

### [0.2.3] - 2026-12-23: battery use of the drivers

#### Added
- Rule-based drivers manage their battery (`race/battery.py`): about half full in free air, spent down to 20% in a fight and slowly filled again, and empty at the flag. Before, cars carried it round 75 to 85% full. `f1-2025-calibrated` and `f1-2026` only.

### [0.2.2] - 2026-12-23: start lights

#### Added
- Start lights in the race window: five columns of lamps on the gantry come on a second apart and go out together, for the start and for a restart after a red flag. A panel at the top shows the same lights from every view, then the reaction time of the car you follow (`viewer/start_lights.py`). No panel covers the lamps from behind or on board any car on the grid; for that the timing tower has no columns of gaps until the lights go out.

#### Changed
- The start gantry stands 28 m after the start line, before the car on pole. It stood at the finish line, which at 18 circuits lies up to 323 m behind the front of the grid.

### [0.2.1] - 2026-12-23: brakes, cooling, side wind and tyres

Models trained on `f1-2025-calibrated` or `f1-2026` before this change learned stronger brakes. `f1` and `f1-2025` drive exactly as before.

#### Added
- `python -m f1sim.realism.stops` and `python -m f1sim.calibrate --brakes`: stops of up to 14 real cars per circuit, timed against the car's ideal lap, and the braking force they ask for.
- Thin air cools the engine and the brake discs less (`Weather.cooling`): 20% less in Mexico City. Teams open the bodywork to make up for it, which costs up to 1.5% more drag. `f1-2025-calibrated` only.
- A side wind carries slipstream and dirty air off the line of the car ahead (`race/wake.py`, `Race.wake_wind`). `f1-2025-calibrated` only.

#### Changed
- `f1-2025-calibrated` and `f1-2026` brake 7% less hard (`brake_grip` 0.80 -> 0.74). Stops of many cars were 5 to 9% too short and are now 1 to 4% too short. On the single reference laps, braking from 260 to 160 km/h is now 5% too long. See `docs/CALIBRATION.md`.
- Tyre wear per circuit and the pit wall's tyre plans are fitted again to the same races for the new brakes; 35 of 42 losses stay inside the measured range.
- The realism report gives no verdict on the hardest braking any more: one lap at 4 samples a second cannot show it.
- Pictures of Spielberg, Sakhir, Montreal and Monaco are ray-traced in Blender from the simulator's cars, circuits and race positions, with light and landscape added; a studio picture of the car is new.

### [0.2.0] - 2026-12-23: the realistic car, driver and race window

New physics applies to `f1-2025-calibrated` and the new `f1-2026`. `f1` and `f1-2025` drive exactly as in 0.1.0. Models trained on `f1-2025-calibrated` before this version learned an older car and need new training.

#### Added
- `f1-2026`, a car to the 2026 rules: 350 kW motor with speed taper and override, no MGU-H, 400 kW engine, wings that open on every straight, 768 kg. `tools/check_2026.py` compares it with the 2026 poles.
- `python -m f1sim.realism`, which reports every error of `f1-2025-calibrated` against real data on 23 circuits, with a limit and a source for each figure.
- Team weekends (`python -m f1sim.season new --teams`): eight cars fitted to 2025, practice, set-ups, qualifying on a shared road, a formation lap and a rolling restart. See `docs/TEAMS.md`.
- A driver for the two newer cars that steers by front-tyre slip and practises every braking zone and corner exit. Alone, it laps within -0.6 to +1.5% of the ideal lap on eight circuits; the old driver was 4.8 to 6.5% slower. `tools/measure_driver.py` measures it.
- Gravel that traps slow cars, wet grass, FIA kerb profiles, published barriers and bumps (`data/runoff`).
- Pit lanes of 22 circuits from OpenStreetMap (`data/pit_lanes_osm`, ODbL), used where measured ones are missing. Their limit lines and boxes are estimates.
- Race window: sound, track map (`O`), steering wheel (`I`), season mode (`Y`, `--season`), key list (`H`), safety car, television and helicopter cameras (`C`), night races, smoke, sparks, and `--quality low|medium|high` (`Q`).
- Single brake discs with telemetry.
- Opt-in effects: fuel that moves the weight (`fuel_tank`), damage on the side that was hit (`sided_damage`), body roll over a kerb (`body_roll`) and lock-ups (`Realism(lock_ups=True)`).
- `tools/check_power.py`, `tools/fit_tyre_roads.py` and `tools/lapping_study.py`.
- README pictures of Monaco, night races, rain, a pit stop and the onboard view, and a 20 s film of Spielberg, Sakhir and Singapore (`docs/images/race-pov-battle.mp4`). `tools/readme_pictures.py` and `tools/readme_charts.py` make the pictures, the film's frames and the charts again.

#### Changed
- Downforce and load sensitivity follow published figures, and tyre friction is fitted again (x 0.85). Ideal laps on 23 circuits are 1.3% faster than real ones, against 3.4% in 0.1.0. Slow corners are 6% too fast, against 13%.
- Tyre wear follows a real dry race on 20 circuits, up from 12. Losses fall inside the measured range for 35 of 42 tyres, up from 24.
- Engine power follows engine speed and the FIA fuel-flow line. The battery fades along a straight while the MGU-H feeds the motor.
- Road edges of ten circuits vary along the lap. Heights of Austin and Miami come from public lidar.
- Pit strategy prices traffic, the tyre sets left and the safety car once. An extra stop must gain 3 s, and Lusail has its 2025 limit of 25 laps a set.
- Drivers dive for a corner from 0.12 s behind instead of 0.26 s, which never worked. A car on a flat tyre drives home at 45 m/s at most.
- Races of rule-based drivers need 30 to 40% less processor time, with identical results.
- `tools/race_trace.py` and `tools/race_event_log.py` use 16 cars by default.
- All other README pictures show this version. The lap chart, circuit overview and architecture diagram are SVG files drawn from the simulator.

#### Fixed
- Slow cars crossed the road in front of a car that was lapping them, or returned to the racing line too early (`race/closing.py`).
- A car leaving the pit lane stopped dead when the road beside it was taken (`race/pit_exit.py`), and could run off in the first corner after it.
- The racing line cut the inside of the last hairpin of Shanghai.
- Cars followed a broken-down car until it stopped, then pushed it. They now pass it.
- Drivers changed to a line that led off the road or into a braking zone, and missed cars beside them in long bends.
- `validate` and `validate_corners` judged `f1-2025-calibrated` on a slower line without circuit wings. `--line curvature` keeps the old way.
- `--drive` with 16 other cars crashed; it now says that 15 is the most.
- Pit asphalt had teeth where a lane bends towards the road (Yas Marina).
- Tests that need private lap data are skipped when it is missing, and `pytest` starts from a clean clone.

#### Known gaps
- Rule-based drivers brake to about 255 km/h in races in a bend at Spielberg (about 1,050 m) that is flat out at over 300. Their practice (`sim/practice.py`) lowers the grip of a bend when the next corner goes wrong, whatever was tried in the bend itself. Other circuits are probably affected.
- Slow corners are too fast, most of all at Sakhir. The hardest braking is 7% too weak.
- Cars overtake 1.4 times per 100 car-laps, against 3.2 in real races.
- Las Vegas cannot be raced, and banking is incomplete.
- The window reports 16x anti-aliasing at every quality level on an NVIDIA laptop card, although `low` asks for none.

## 0.1.x: circuits, environment and basic car

Built from 19 to 21 December 2026. The details, the pictures and what can and cannot be dated are in the [archive of 0.1.x](docs/archive/0.1.x/README.md).

| Version | Date | Upgrade |
| --- | --- | --- |
| 0.1.6 | 2026-12-21 | Documentation, MIT licence, telemetry pictures and the first film |
| 0.1.5 | 2026-12-21 | Mixed grids of 16 cars, aggressive racing, cloud training launcher |
| 0.1.4 | 2026-12-21 | Eight real teams, uneven grip left and right, dirty-air heating |
| 0.1.3 | 2026-12-21 | Barriers and catch fences, first bug hunt over full race distances |
| 0.1.2 | 2026-12-21 | 23 circuits with run-off, seasons, training among other cars |
| 0.1.1 | 2026-12-20 | Full races with race control, and a car calibrated to real laps |
| 0.1.0 | 2026-12-19 | First snapshot: 16 circuits, headless environment, two cars, seven learning algorithms |
