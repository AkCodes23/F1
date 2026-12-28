# Telemetry and logging

The simulator records the kind of data a pit wall monitors during a race, at 20 Hz (`dt = 0.05 s`). Telemetry is opt-in. Training loops never allocate a `Telemetry` object, so recording adds zero cost during reinforcement learning.

Every channel belongs to one of two lists. If the physics computes it, it gets a `read` function and appears in the live panel and CSV logs. If a real Formula 1 car measures something this car model does not simulate yet, it is declared without a `read` function and listed under `not_modelled` in `channels.json`. Nothing is fabricated.

## Live pit-wall panel

Press `T` in any race or live viewer window to open the pit-wall panel. Press `P`, click a tab, or hit number keys `1` to `0` to switch pages. Charts scroll across the latest 15 seconds of history and redraw at 10 Hz (every other physics step). The G-G circle in the top-right corner scales to `6.0 g` full deflection, with braking upward and left turns pushing the dot right.

![Overview page onboard a Ferrari at Monza: speed, throttle and brake, steering, G traces and the G-G circle](images/telemetry-overview.jpg)

![Engine page behind an Aston Martin at Suzuka: battery, motor power, power at the wheels and engine speed](images/telemetry-engine.jpg)

![Aero page with a Mercedes and a Ferrari at Sakhir: downforce, drag, aero balance and ride height](images/telemetry-aero.jpg)

![Tyre page behind a Mercedes at Spa: surface and core temperature, wear and grip used](images/telemetry-tyres.jpg)

### All 10 pages on `f1-2025-calibrated`

Pages hide themselves automatically when the active car model lacks their trigger channel. In a full race with `f1-2025-calibrated`, all 10 pages are active.

| Tab | Full title | Trigger channel | Rolling charts | Key numeric readouts |
| --- | --- | --- | --- | --- |
| `Overview` | Overview | `gear` | Speed, throttle and brake, steering, long and lat G | Gear, RPM, power, downforce, axle grip used, slip, body slip, tyres, fuel, battery |
| `Tyres` | Tyres | `compound` | Front and rear surface temp, core temp, wear, grip used | Compound, laps and km on set, graining, sliding heat, axle load and slip |
| `Wheels` | Wheels | `tyre_load_fl` | Left and right front/rear surface temp and load | Four-corner surface and inside temp, wear, psi, load, kerb strike, roll split, flat spots, shake, locked wheels |
| `Damage` | Damage | `damage_nose` | Nose and floor damage, front and rear suspension | Broken shares, last failure type, broken-down flag, four-corner suspension |
| `Brakes` | Brakes | `axle_brake_temp_front` | Disc temp, brake power, pedal, front disc share | Disc temps per axle and per wheel, cooling ducts, bite left, bias set, current front share, ERS harvest, braking G |
| `Engine` | Engine and battery | `ers_charge` | Battery %, MGU-K kW, wheel power kW, RPM | Engine and ERS modes, MJ used and recovered, turbine and MGU-H direct kW, fuel, fuel flow and its limit, power at this rpm, radiator openings, coolant, turbo |
| `Aero` | Car and aero | `downforce` | Downforce, drag, aero balance, ride height F/R | Lift-to-drag, DRS state and flap %, yaw loss, wing changes, pitch, roll, plank load |
| `Weather` | Track and weather | `rain` | Track grip, water depth, head/crosswind, side push | Air and road temps, rain rate, clouds, wind angle, local grip |
| `Race` | Race | `position` | Gap ahead, gap behind, slipstream and dirty air, speed | Place, gaps, laps left, DRS allowed, passes, contacts, stops, saving modes |
| `Control` | Race control | `race_control` | Speed, sector flag | Race state, local flag, blue flag, time penalty, track-limits count |

The simpler `f1` car replaces `Overview` with a trimmed single-axle overview (`SIMPLE_OVERVIEW`, triggered by `steer_demand`).

## Logged flying lap trace

The plot below comes straight from a headless 20 Hz log at Spielberg on `f1-2025-calibrated`, version 0.2.0, one car alone in a race. It covers one flying lap without a stop (`69.64 s`, `299 km/h` top speed, `-4.0 g` peak braking, `4.2 g` sideways held for a quarter of a second, `32.4 kN` most downforce and `1.52 MJ` from the battery). Single samples over kerbs go higher sideways, up to `6.9 g`. No smoothing was applied. The dip at about 1,050 m is a known fault of the rule-based driver: the bend there is flat out for a real car and for the same driver outside a race.

`python tools/readme_charts.py` draws it, the circuit overview and the architecture diagram; `python tools/readme_pictures.py` takes the pictures of the race window.

![Logged 20 Hz Spielberg flying lap of version 0.2.0: speed, pedals, downforce, ride height, electric power and battery against distance](images/telemetry-lap-trace.svg)

## Disk logging format (`--log`)

Pass `--log <folder>` to `grand_prix`, `f1sim-drive`, `f1sim-watch`, or `RaceSession(..., log=Path(...))` to write structured logs while the simulation runs.

| File | Format | Contents |
| --- | --- | --- |
| `channels.json` | JSON | Car labels, metadata for all 166 modelled channels (`unit`, `group`, `about`), and all 9 `not_modelled` channels. |
| `car1.csv` to `carN.csv` | CSV | One row per active physics step at 20 Hz. Blank cells represent `NaN` (for example, brake share while off the brakes). |
| `events.jsonl` | JSON Lines | Discrete race events (`lap`, `off track`) with stint, simulation time, track distance, speed, and sector splits. |
| `out/pit_stops/` | Text/CSV table | Written automatically by `grand_prix` with every pit stop made during the race. |

### Sample `car1.csv` rows (Spielberg braking zone, selected columns)

```csv
time,lap,distance,speed,gear,rpm,throttle,brake,long_g,lat_g,downforce,ers_charge
79.2441,2,395.7735,176.9084,5,9330.612,0,52.5563,-2.8637,-0.4442,7.2875,87.4769
79.2941,2,398.1968,172.0122,5,9072.3715,0,50.8946,-2.7728,-0.573,6.8668,87.6194
79.3441,2,400.5526,167.2837,4,10481.4328,0,49.0662,-2.6778,-0.7281,6.4831,87.7619
79.3941,2,402.844,162.7359,4,10196.4833,0,47.0636,-2.5755,-0.8962,6.1306,87.9044
79.4441,2,405.0735,158.3878,4,9924.0455,0,44.8463,-2.4624,-1.0065,5.7731,88.0469
```

### Sample `events.jsonl` entries

```json
{"car": 0, "event": "lap", "stint": 1, "time": 144.144, "distance": 1.4, "speed": 279.0, "lap_time": 69.919, "sectors": [23.516, 24.782, 21.622], "standing": false}
{"car": 0, "event": "lap", "stint": 1, "time": 244.644, "distance": 523.4, "speed": 137.5, "lap_time": 86.592, "sectors": [23.432, 24.645, 38.515], "standing": false}
```

## Binary replay format (`.f1replay`)

Pass `--record out/race.f1replay` to save every car's physical state per step without writing wide telemetry CSVs. Files are fixed-offset binary records (`src/f1sim/viewer/replay.py`), so `Replay` memory-maps them with NumPy only and never loads long races into RAM.

1. **`FILE_HEADER` (16 bytes):** `magic` (`b"F1RP"`, `S4`), `version` (`<u2`, value `1`), `cars` (`<u2`), `meta_bytes` (`<u4`), `dt` (`<f4`).
2. **Metadata block (`meta_bytes` bytes):** UTF-8 JSON with circuit metadata, car names, teams, codes, numbers, and livery colours.
3. **Repeated step records (`HEADER` + `N * CAR`):**
   - `HEADER` (28 bytes): `magic` (`b"F1GV"`), `version`, `kind` (`1` state, `2` meta), `spare`, `frame` (`<u4`), `cars` (`<u2`), `spare2`, `time` (`<f8`), `rate` (`<f4`).
   - `CAR` (76 bytes per car): `x`, `y`, `height`, `heading`, `pitch`, `roll`, `steer`, `speed`, `throttle`, `brake`, `distance`, `gap_leader`, `gap_ahead`, `lap_time`, `last_lap`, `best_lap` (16 float32 fields), followed by `gear`, `compound`, `flags` (bitmask `1` DRS, `2` off track, `4` out, `8` finished), `position` (`u1`), `lap`, `spawns`, `tyre_laps`, `spare` (4 uint16 fields).

Writers flush every 100 frames (5 seconds of simulated time) and never overwrite an existing file. If a path exists, a numbered suffix is appended automatically.

```python
from f1sim.viewer.replay import Replay

replay = Replay("out/race.f1replay")
print(len(replay), "frames,", round(replay.duration, 1), "s")
speed_kmh = replay.channel("speed")[:, 0] * 3.6  # (steps,) for car 0
```

## Python `Telemetry` API

Use `Telemetry` directly in headless scripts or notebooks:

```python
from pathlib import Path
from f1sim.viewer.grand_prix import RaceSession

session = RaceSession("Spielberg", cars=4, laps=3, seed=0, log=Path("out/demo_log"))
for _ in range(int(150.0 / session.sim.dt)):
    session.step()

latest = session.telemetry.latest(0)          # dict[str, float] for car 0
history = session.telemetry.table(0)          # dict[str, np.ndarray] for kept samples
window = session.telemetry.recent(0, ("speed", "brake"), 300)
print("Best flying lap:", session.telemetry.best_lap(0))
print("Recent events:", list(session.telemetry.events)[-3:])
session.telemetry.close()
```

To expose new telemetry from a physics module, return `Channel(name, group, unit, about, read_fn)` objects from your `Effect.channels()` method. `Telemetry`, `LogFiles`, and `PitWall` pick them up automatically.

## Comparing against real OpenF1 laps

Raw OpenF1 telemetry stays out of the repository. Fetch it locally to run corner-by-corner comparisons and trace diagnostics.

```bash
# Download fastest 2023 to 2025 qualifying laps into data/reference/
uv run python tools/fetch_real_laps.py

# Check corner speeds, braking points, and traces against real data
uv run python -m f1sim.validate_corners --car f1-2025-calibrated

# Every error of the calibrated car on all circuits, with a limit for each
uv run python -m f1sim.realism

# Log and replay deterministic full-distance race incidents
uv run python tools/race_event_log.py Monza 53 1
uv run python tools/race_trace.py Spielberg 71 2 3519 3523.6 0,4
```

OpenF1 places cars on one fixed curve per circuit (see [CALIBRATION.md](CALIBRATION.md)), so use it for speeds, gears, pedals, and lap times rather than lateral driving lines or road widths.

## Full modelled channel catalog (166 channels)

Recorded on `f1-2025-calibrated` in a full race with all default effects active. Channels marked `IDLE` (`ers_deploy`, `turbine_power`, `fuel_flow`, `grip_used`) read `0.0` while a car is carried through the pit lane.

### Timing (7)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `stint` | - | Counts up each time the car is put back on track. |
| `time` | s | Since the car was placed. |
| `lap` | - | Lap being driven. 0 before first crossing the line. |
| `lap_time` | s | Since the line was crossed. |
| `sector` | - | 1 to 3, equal thirds of the lap. |
| `delta` | s | To the best flying lap at the same place. + is slower. |
| `delta_last` | s | To the lap before, if that was a full flying lap. + is slower. |

### Motion (5)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `speed` | km/h | Forwards or backwards. |
| `long_g` | g | + accelerating, - braking. |
| `lat_g` | g | + turning left. |
| `yaw_rate` | deg/s | + turning left. |
| `body_slip` | deg | Angle between where the car points and where it goes, + moving left. |

### Driver (4)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `throttle` | % | No extra note. |
| `brake` | % | No extra note. |
| `steer_input` | % | + left. |
| `steer_angle` | deg | At the road wheels, + left. |

### Grip (3)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `grip_used` | % | Share of the grip available. of the busier axle where there are two. |
| `grip_limit` | g | Grip of the car as built at this speed, on new tyres and a dry road. |
| `aero_grip` | g | Part of grip_limit that comes from speed. |

### Position (8)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `distance` | m | Along the centreline from the line. |
| `x` | m | No extra note. |
| `y` | m | No extra note. |
| `offset` | m | From the centreline, + left. |
| `edge_left` | m | To the left track limit. |
| `edge_right` | m | To the right track limit. |
| `track_angle` | deg | Heading relative to the track, + left. |
| `off_track` | - | 1 when past a track limit. |

### Power (3)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `drag` | g | Deceleration from air resistance. |
| `power` | W/kg | + engine, - brakes, per kg of car. |
| `engine_power` | kW | At the rear wheels, engine and electric motor together. |

### Engine (8)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `gear` | - | 1 to 8. |
| `rpm` | rpm | Engine speed. |
| `engine_mode` | - | 0 save, 1 standard, 2 push. |
| `engine_temp` | C | Coolant temperature. |
| `engine_protection` | % | Power left by the engine's heat protection. |
| `engine_braking` | kW | Power the closed engine takes from the rear wheels. |
| `turbo_boost` | % | Boost there, of what full throttle needs. |
| `engine_share` | % | Power of the engine at full throttle over that at 11,100 rpm. |

### Aero (9)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `drs` | - | 1 when the rear wing flap is open. |
| `downforce` | kN | No extra note. |
| `air_drag` | kN | No extra note. |
| `lift_to_drag` | - | Downforce per drag. |
| `aero_balance` | % | Share of the downforce on the front axle. |
| `flap_position` | % | How far the DRS flap has opened. |
| `yaw_downforce` | % | Downforce left by the angle the car moves at. |
| `air_angle` | deg | Between the nose and the air that meets it, + coming from the right. |
| `side_force` | kN | Push of the wind, + to the left. |

### Brakes (12)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `brake_share` | % | Share of the disc braking done in front, only while braking. the motor brakes the rear too. |
| `brake_power_front` | kW | Heat going into the brakes, front axle. |
| `brake_power_rear` | kW | Heat going into the brakes, rear axle. |
| `axle_brake_temp_front` | C | Disc temperature, front axle. |
| `axle_brake_temp_rear` | C | Disc temperature, rear axle. |
| `brake_temp_fl` | C | Disc temperature, front left. |
| `brake_temp_fr` | C | Disc temperature, front right. |
| `brake_temp_rl` | C | Disc temperature, rear left. |
| `brake_temp_rr` | C | Disc temperature, rear right. |
| `axle_brake_bite_front` | % | Braking left by the disc temperature, front axle. |
| `axle_brake_bite_rear` | % | Braking left by the disc temperature, rear axle. |
| `brake_bias` | % | Share of braking asked of the front axle. |

### Chassis (7)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `car_mass` | kg | With driver and fuel. |
| `flat_shake` | g | Shaking from flat spots. |
| `ride_height_front` | mm | Floor to road, front axle. |
| `ride_height_rear` | mm | Floor to road, rear axle. |
| `pitch` | deg | Floor against road, + nose down. includes the rake of the set-up. |
| `roll` | deg | + leaning to the right, as when turning left. |
| `plank_load` | kN | Carried by the plank on the road. |

### Axles (6)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `axle_load_front` | kN | Weight and downforce carried, front axle. |
| `axle_load_rear` | kN | Weight and downforce carried, rear axle. |
| `axle_slip_front` | deg | Tyre slip angle, front axle. |
| `axle_slip_rear` | deg | Tyre slip angle, rear axle. |
| `axle_used_front` | % | Share of the tyres' grip in use, front axle. |
| `axle_used_rear` | % | Share of the tyres' grip in use, rear axle. |

### Tyres (39)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `tyre_power_front` | kW | Heat from the tyres sliding sideways, front axle. |
| `tyre_power_rear` | kW | Heat from the tyres sliding sideways, rear axle. |
| `axle_tyre_temp_front` | C | Tyre surface temperature, front axle. |
| `axle_tyre_temp_rear` | C | Tyre surface temperature, rear axle. |
| `axle_tyre_core_front` | C | Temperature inside the tyre, front axle. |
| `axle_tyre_core_rear` | C | Temperature inside the tyre, rear axle. |
| `axle_tyre_grain_front` | % | Surface torn by sliding while cold, front axle. |
| `axle_tyre_grain_rear` | % | Surface torn by sliding while cold, rear axle. |
| `axle_tyre_wear_front` | % | Tyre life used. 100 is the end of a normal stint, front axle. |
| `axle_tyre_wear_rear` | % | Tyre life used. 100 is the end of a normal stint, rear axle. |
| `axle_tyre_grip_front` | % | Grip left by temperature, wear and graining, front axle. |
| `axle_tyre_grip_rear` | % | Grip left by temperature, wear and graining, rear axle. |
| `tyre_km` | km | Distance on this set. |
| `compound` | - | 0 soft, 1 medium, 2 hard, 3 intermediate, 4 wet. |
| `tyre_laps` | - | Laps on this set. |
| `tyre_pressure_fl` | psi | Pressure, front left. |
| `tyre_pressure_fr` | psi | Pressure, front right. |
| `tyre_pressure_rl` | psi | Pressure, rear left. |
| `tyre_pressure_rr` | psi | Pressure, rear right. |
| `tyre_load_fl` | kN | Load on the tyre, front left. |
| `tyre_load_fr` | kN | Load on the tyre, front right. |
| `tyre_load_rl` | kN | Load on the tyre, rear left. |
| `tyre_load_rr` | kN | Load on the tyre, rear right. |
| `kerb_strike_fl` | kN | Load a kerb adds, front left. |
| `kerb_strike_fr` | kN | Load a kerb adds, front right. |
| `kerb_strike_rl` | kN | Load a kerb adds, rear left. |
| `kerb_strike_rr` | kN | Load a kerb adds, rear right. |
| `tyre_temp_fl` | C | Surface temperature, front left. |
| `tyre_temp_fr` | C | Surface temperature, front right. |
| `tyre_temp_rl` | C | Surface temperature, rear left. |
| `tyre_temp_rr` | C | Surface temperature, rear right. |
| `tyre_core_fl` | C | Temperature inside the tyre, front left. |
| `tyre_core_fr` | C | Temperature inside the tyre, front right. |
| `tyre_core_rl` | C | Temperature inside the tyre, rear left. |
| `tyre_core_rr` | C | Temperature inside the tyre, rear right. |
| `tyre_wear_fl` | % | Tread used, front left. |
| `tyre_wear_fr` | % | Tread used, front right. |
| `tyre_wear_rl` | % | Tread used, rear left. |
| `tyre_wear_rr` | % | Tread used, rear right. |
| `flat_spot_fl` | % | Flat patch on the front left tyre, 100 the worst. |
| `flat_spot_fr` | % | Flat patch on the front right tyre, 100 the worst. |
| `flat_spot_rl` | % | Flat patch on the rear left tyre, 100 the worst. |
| `flat_spot_rr` | % | Flat patch on the rear right tyre, 100 the worst. |

### Ers (8)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `ers_used_lap` | MJ | Taken from the battery by the motor this lap. |
| `ers_recovered_lap` | MJ | Put into the battery in braking this lap. |
| `turbine_power` | kW | From the exhaust turbine, into the battery or straight to the motor. |
| `ers_charge` | % | Battery state of charge. |
| `ers_deploy` | kW | Electric power, + deploying. |
| `ers_mode` | - | 0 auto, 1 harvest, 2 balanced, 3 deploy, 4 off, 5 race. |
| `ers_harvest` | kW | Recovered from the rear axle in braking. |
| `mguh_direct_power` | kW | From the exhaust turbine straight to the motor. |

### Fuel (3)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `fuel_mass` | kg | Fuel on board. |
| `fuel_flow` | kg/h | Fuel flow. |
| `fuel_limit` | kg/h | Most fuel that the rules allow at this engine speed. |

### Set-up (7)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `wing_front` | - | Front wing, -1 least to 1 most downforce. |
| `wing_rear` | - | Rear wing, -1 least to 1 most downforce. |
| `setup_grip` | % | Cornering grip of this set-up against the standard one. |
| `cooling_opening` | - | Bodywork openings, -1 closed to 1 open. |
| `roll_front` | % | Share of the sideways weight transfer taken by the front axle. |
| `brake_duct_front` | - | Front brake ducts, -1 taped up to 1 open. |
| `brake_duct_rear` | - | Rear brake ducts, -1 taped up to 1 open. |

### Weather (9)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `track_water` | mm | Water under the tyres. |
| `surface_grip` | % | Grip of rubber, marbles and water. |
| `headwind` | km/h | + from ahead. |
| `crosswind` | km/h | + blowing to the left. |
| `wind_speed` | km/h | With gusts. |
| `air_temp` | C | Air temperature. |
| `road_temp` | C | Road temperature. |
| `rain` | mm/h | Rain falling now. |
| `cloud` | % | Sky covered by clouds. |

### Damage (8)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `damage_nose` | % | Front wing broken. |
| `damage_floor` | % | Floor and rear wing broken. |
| `failure` | - | Last thing that failed: 0 nothing, 1 engine, 2 gearbox, 3 brakes, 4 hydraulics, 5 suspension, 6 crash damage. |
| `car_stopped` | - | 1 when a failure has stopped the car. |
| `suspension_fl` | % | Front left suspension left. |
| `suspension_fr` | % | Front right suspension left. |
| `suspension_rl` | % | Rear left suspension left. |
| `suspension_rr` | % | Rear right suspension left. |

### Race (20)

| Channel | Unit | Meaning |
| --- | --- | --- |
| `position` | - | Place now. empty for a car that is out. |
| `gap_ahead` | s | To the car ahead, at this car's speed. |
| `gap_behind` | s | To the car behind, at that car's speed. |
| `gap_leader` | s | To the leader, at this car's speed. |
| `laps_to_go` | - | Laps left, with the one being driven. |
| `drs_allowed` | - | 1 inside a zone after being within a second at its detection line. |
| `tow` | % | Drag saved in the slipstream. |
| `dirty_air` | % | Downforce lost behind other cars, both axles. |
| `passes` | - | Places gained by overtaking. |
| `contacts` | - | Touches with other cars. |
| `pit_stops` | - | Stops made. |
| `in_pit` | - | 1 in the pit lane. |
| `pit_call` | - | Tyre the car will stop for, numbered as `compound`. empty when not called in. |
| `flag` | - | At this car's place: 0 green, 1 yellow, 2 double yellow. |
| `blue_flag` | - | 1 when about to be lapped. |
| `race_control` | - | 0 green, 1 VSC, 2 VSC ending, 3 safety car, 4 in this lap, 5 restart, 6 red flag. |
| `penalty` | s | Added to the finishing time unless served. |
| `track_limits` | - | Times off the track. |
| `fuel_saving` | % | How early the driver lifts to save fuel. |
| `tyre_saving` | % | How gently the driver corners to save tyres. |

## Placeholder channels declared as not modelled (9)

These entries appear under `not_modelled` in `channels.json` on `f1-2025-calibrated`. No values are fabricated for them.

| Channel | Group | Unit | Meaning |
| --- | --- | --- | --- |
| `steer_demand` | grip | % | Cornering asked for; above 100 the car understeers. |
| `tyre_slip_fl` | tyres | deg | Slip angle, front left. |
| `tyre_slip_fr` | tyres | deg | Slip angle, front right. |
| `tyre_slip_rl` | tyres | deg | Slip angle, rear left. |
| `tyre_slip_rr` | tyres | deg | Slip angle, rear right. |
| `ride_height_fl` | chassis | mm | Floor to road, front left. |
| `ride_height_fr` | chassis | mm | Floor to road, front right. |
| `ride_height_rl` | chassis | mm | Floor to road, rear left. |
| `ride_height_rr` | chassis | mm | Floor to road, rear right. |
