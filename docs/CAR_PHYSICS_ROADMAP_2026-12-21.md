# Local car physics and subsystem upgrade roadmap (2026-12-21)

Target car is `f1-2025-calibrated` only. Project rules:

- `f1` and `f1-2025` stay bit-identical (`tests/test_simple_car_unchanged.py`).
- Every new physics feature enters through `src/f1sim/sim/effects.py` or opt-in `ConditionParams`, defaults to off, carries `[R]`, `[M]`, `[P]`, `[F]`, or `[E]` source marks, and appears in `docs/FEATURES.md`.
- The full car with all effects enabled must stay at or above 25,000 car-steps/s and within 25% of baseline (138,050.6 car-steps/s measured).
- Keep files under about 400 lines and functions under 50 lines. Write a failing test before each fix.

## 1. Aerodynamics (`car/wings.py`, `sim/airflow.py`, `sim/ride.py`, `race/wake.py`)

- **Current state.** Circuit drag and wing levels `[M]`, yaw downforce and drag sensitivity beyond `free_yaw_deg = 3.0` (`[P]`/`[E]`), crosswind push and yaw moment, DRS flap travel time (`0.15 s` open, `0.10 s` close `[E]`), ride-height floor sensitivity (`floor_share = 0.6`), and `FRONT_SHIFT = 0.29` dirty-air balance shift.
- **Gaps.** Ride height, pitch, roll, and yaw multiply independently instead of together. Front-wing ground proximity and aeroelastic flex are absent. Side-by-side bow-wave and suction effects are absent.
- **Planned opt-in upgrades.**
  1. Coupled aero map `C_L(h_front, h_rear, yaw, roll)` `[E]` replacing separable multipliers once pitch-yaw CFD reference points exist.
  2. Front-wing aeroelastic load shed `[E]` scaling high-speed drag and downforce ratio above `260 km/h` to match Monza and Spa straight-line curves. Not supported by the laps so far: above 310 km/h the car already pulls slightly too hard (CALIBRATION.md).
  3. DRS stall-recovery hysteresis `[E]` modeling downforce re-attachment lag after closing the flap into braking zones.
  4. Done after 0.2.0: crosswind-drifted wake `[P]` offsetting the wake centreline downstream by `crosswind * t_wake` in `race/wake.py`.
  5. Side-by-side aerodynamic interaction `[E]` modeling front-wing suction and push when overlapping within 1.5 car widths.

## 2. Engine and power unit (`car/condition_kernel.py`, `sim/turbo.py`, `sim/power_unit.py`, `sim/cooling.py`, `sim/engine_age.py`)

- **Current state.** `596 kW` ICE `[E]` plus `54 kW` MGU-H `[F]`, `0.31 kg/km` race fuel on `f1-2025-calibrated` `[M]`, seamless `3 ms` upshift `[R]`, `75 kW` engine braking `[E]`, turbo response lag `[E]`, engine wear degradation across weekend mileage (`sim/engine_age.py`), and opt-in `35 C` dirty-air radiator intake heating (`sim/cooling.py`).
- **Gaps.** Flat peak-power envelope instead of a detailed RPM torque curve and `100 kg/h` fuel-flow cap kink at `10,500 rpm`. Simplified air-density impact on ICE versus turbo boost map. Coolant-only thermal derating without oil or intercooler lag.
- **Planned opt-in upgrades.**
  1. Full RPM torque curve and fuel-flow cap `[R]`/`[E]` enforcing `100 kg/h` max flow above `10,500 rpm` with drop-off above `12,500 rpm`.
  2. Altitude and intake-temperature compressor map `[P]` modeling higher turbo spool speed at altitude (`MexicoCity`, `Spielberg`).
  3. Separate oil, coolant, and intercooler thermal lumps `[E]` with distinct overheating thresholds and lift-and-coast recovery rates.
  4. Engine mode mixture and ignition maps `[E]` coupling `save`, `standard`, and `push` to exhaust heat (MGU-H energy) and ICE thermal stress.

## 3. Brakes (`car/condition_kernel.py`, `sim/power_unit.py`, `sim/drivetrain.py`)

- **Current state.** Per-axle carbon-carbon disc temperature (`disc_front`, `disc_rear`), cold and hot fade S-curves, configurable front and rear bias (`0.40` to `0.80`), brake migration (`+-0.10`), BBW lag (`response_s`), and BBW fault modes (`stuck`, `lost`, `bypass`).
- **Gaps.** Single temperature per axle with no left-right split when turning or riding in dirty air. No brake-duct cooling sensitivity or glazing recovery. Lock-up loss (`slide_loss`) is off because rule and keyboard drivers use full-pedal braking.
- **Planned opt-in upgrades.**
  1. Four-corner carbon-carbon disc thermal model (`FL, FR, RL, RR`) `[P]`/`[E]` coupled to wheel speed, brake-duct opening, and dirty-air wake heating.
  2. Cold glazing and high-temperature oxidation wear `[E]` degrading friction transiently below `250 C` and permanently above `1000 C`.
  3. Load-linked per-wheel lock-up trigger `[P]` comparing requested corner brake torque against `mu * Fz * R_wheel` from `sim/wheels.py` and feeding `sim/flat_spots.py`.

## 4. Tyres (`car/compounds.py`, `car/condition_kernel.py`, `sim/wheels.py`, `sim/pressure.py`, `sim/flat_spots.py`, `sim/weather.py`)

- **Current state.** 2025 `C1` to `C6` compounds with circuit nominations `[R]`, 2-lump thermal model (surface and core), thermal ageing and wear cliff, graining, 4-wheel load transfer and wear split (`sim/wheels.py`), opt-in `split_yaw`, pressure growth (`sim/pressure.py`), flat spots (`sim/flat_spots.py`), wet crossovers fitted to Pirelli `[R]`, and post-warmup `tyre_plans.py`.
- **Gaps.** Shared `IDEAL_TEMP = 101.0 C` across all 6 compounds. No combined-slip Pacejka curve or explicit load sensitivity. No tyre relaxation length. No carcass-to-rim heat exchange from brake discs. Smooth circuits (`Monza`, `MexicoCity`) still show 70 or more lap lives before cliff in `tools/check_tyres.py`.
- **Planned opt-in upgrades.**
  1. Compound-specific optimal temperature windows `[E]` where softer compounds peak `3` to `6 C` cooler with sharper overheating drop-off than `C1` and `C2`.
  2. Load-sensitive combined-slip friction ellipse `[P]` (`mu ~ Fz^-b`, `b` around `0.12` to `0.20` `[E]`) replacing linear load-to-grip scaling.
  3. Tyre relaxation length `[P]` adding first-order lag (`tau = L_relax / max(v, v_min)`) on lateral and longitudinal force buildup.
  4. Three-layer thermal model with brake-rim radiation `[P]` (tread surface, carcass bulk, and rim/gas temperature feeding `sim/pressure.py`).
  5. Refit smooth-circuit wear and ageing cliff against all 12 measured races in `tools/check_tyres.py`, plus an optional Lusail 25-lap max-stint rule `[R]`.
  6. Drying-line intermediate and wet overheating `[E]` penalizing treaded tyres when `water < 0.05 mm` and road temperature exceeds `25 C`.

## 5. Chassis and mass properties (`car/dynamic.py`, `sim/ride.py`, `sim/wheels.py`, `sim/damage.py`)

- **Current state.** Static CG height and distribution, constant yaw and pitch inertia, symmetric front-wing and floor damage (`sim/damage.py`), and suspension wear from kerbs.
- **Gaps.** Burning `100 kg` of fuel changes mass only, not CG height, fore-aft balance, or inertia. Front-wing endplate and floor-edge damage do not create asymmetric yaw or roll pull.
- **Planned opt-in upgrades.**
  1. Fuel-dependent CG and inertia tensor `[P]` lowering CG height and updating `I_xx`, `I_yy`, and `I_zz` as fuel drains from about `110 kg` down to `2 kg`.
  2. Asymmetric damage aero and balance pull `[E]` splitting nose and floor damage into left and right halves.
  3. Chassis torsional compliance coupling `[E]` blending front and rear roll-moment distribution under peak lateral load.

## 6. Suspension and ride height (`sim/ride.py`, `sim/wheels.py`, `sim/road_bumps.py`, `track/bumps.py`)

- **Current state.** Two-axle spring, damper, and heave model with 10 substeps, kerb climb, plank contact friction, optional porpoising flow lag (`RideParams.porpoising`, off by default), and wave-based circuit roughness (`track/bumps.py`).
- **Gaps.** No independent four-corner spring and damper with front and rear ARB and heave element. Symmetric bump and rebound damping. No anti-dive or anti-squat geometry. No dynamic camber gain. Bumps are uniform waves rather than mapped corner bumps.
- **Planned opt-in upgrades.**
  1. Four-corner plus heave plus ARB suspension solver `[P]` unifying `Ride` and `Wheels` so single-wheel kerbs excite both roll and heave.
  2. Asymmetric bump and rebound damping and progressive bump stops `[P]` preventing bottoming spikes on high-speed compression (`Eau Rouge`, `Copse`, `130R`).
  3. Anti-dive and anti-squat pitch ratios `[P]` reducing nose dive under braking and stabilizing ground-effect floor height.
  4. Dynamic camber gain curve `[P]` linking suspension travel and body roll to contact-patch grip.
  5. Wheel-hop and kerb unload limit `[P]` clamping vertical load to zero when airborne with re-contact damping.
  6. Mapped real-circuit bump locations `[M]`/`[E]` replacing uniform sinusoidal waves once public telemetry or scan data exists.

## 7. Transmission and differential (`sim/drivetrain.py`, `car/dynamic.py`, `sim/wheels.py`, `race/starts.py`)

- **Current state.** Measured 8-gear ratios `[M]`, `3 ms` seamless upshift `[R]`, `75 kW` engine braking `[E]`, opt-in `slide_loss`, and reaction plus clutch launch model (`race/starts.py`).
- **Gaps.** No per-wheel rotational inertia or angular speed (`omega_fl` to `omega_rr`). No limited-slip differential torque split between `RL` and `RR`. No downshift rev-matching stability disturbance.
- **Planned opt-in upgrades.**
  1. Per-wheel angular velocity states (`omega_fl` to `omega_rr`) and slip ratios (`kappa`) `[P]` for traction and brake modulation without heuristic `slide_loss`.
  2. Electronic differential map `[P]`/`[E]` with separate entry (coast), mid (throttle), and exit locking percentages.
  3. Clutch bite-point and thermal slip `[E]` expanding `race/starts.py` for launch wheelspin and anti-stall recovery.
  4. Downshift engine-braking torque pulse `[E]` modeling rear-axle lock tendency on aggressive downshifts.

## 8. Battery and electric deployment (`car/condition_kernel.py`, `sim/power_unit.py`, `sim/energy_plan.py`)

- **Current state.** `4 MJ` ES capacity and lap deploy limit `[R]`, `2 MJ` MGU-K harvest limit `[R]`, `mguh_direct` direct turbine-to-motor feed (`[R]`/`[F]`), `mguh_direct_power` telemetry, `Budget.update` with `INCOME_SMOOTH = 0.5` damping (`0.0263` 9-lap charge oscillation), and player-selectable `race`, `deploy`, and `harvest` modes.
- **Gaps.** No battery cell internal resistance or thermal derating. Fixed `KEPT_CHARGE = 0.6` target regardless of race battle state. No speed-dependent straight-line deployment clipping. No 2026 regulation preset.
- **Planned opt-in upgrades.**
  1. Battery thermal and internal-resistance model `[P]` (`I^2 * R` losses tapering power above cell temperature limit).
  2. Speed-dependent deployment clipping `[R]`/`[E]` tapering MGU-K deploy near the end of long straights (`Monza`, `Baku`, `Spa`) when lap deploy quota is tight.
  3. Tactical SOC budgeting `[E]` allowing `RaceDrivers` to harvest toward `0.85` before planned DRS attacks or defend down to `0.25` when threatened.
  4. 2026 power unit preset `[R]` (`350 kW` MGU-K, no MGU-H, active aero X and Z modes) as a separate opt-in car entry without altering `f1-2025-calibrated`.

## 9. Track geometry, surface, and validation gates (`track/`, `sim/runoff.py`, `validate_corners.py`)

- Ideal laps on Spielberg, Monza, and Spa remain 1.4% to 2.6% slower than real laps, while slow corners at Sakhir, Baku, Singapore, and Jeddah run 9% to 23% faster (`docs/FEATURES.md`). Better non-OpenF1-snapped road widths and curvatures yield larger realism gains than retuning grip constants.
- Add wet grass and gravel friction plus gravel bogging depth in `sim/runoff.py`.
- Validation gates for every subsystem change:
  1. `tests/test_simple_car_unchanged.py` passes (bit-identical `f1` and `f1-2025`).
  2. Corner-by-corner OpenF1 speed, gear, and pedal trace check (`validate_corners.py`, `validate_traces.py`).
  3. `tools/check_tyres.py` passes on all 12 measured races for any tyre or thermal edit.
  4. 64-car throughput benchmark stays at or above 25,000 car-steps/s and within 25% of baseline.
  5. 16-car, 3-circuit race event log (`tools/race_event_log.py` on Monza, Spielberg, and Silverstone) confirms contacts and retirements do not spike.
