# Local Car Physics and Subsystem Upgrade Roadmap (2026-12-21)

Owner: the maintainer. Target car: `"f1-2025-calibrated"` only.
Hard rules from `RULES.md` and `docs/FEATURES.md`:
- `"f1"` and `"f1-2025"` stay bit-identical (`tests/test_simple_car_unchanged.py`).
- Every new physics feature joins through `src/f1sim/sim/effects.py` (or opt-in `ConditionParams`), defaults to **off**, carries `[R]`/`[M]`/`[P]`/`[F]`/`[E]` marks, and is documented in `docs/FEATURES.md`.
- Full car with all effects must stay `>= 25,000` car-steps/s and `<= 25%` slower than baseline (`138,050.6` car-steps/s measured today).
- Keep files under ~400 lines and functions under 50 lines; write a failing test before each fix.

## 1. Aerodynamics (`car/wings.py`, `sim/airflow.py`, `sim/ride.py`, `race/wake.py`)
- **Current**: Circuit drag/wing levels `[M]`, yaw downforce/drag sensitivity beyond `free_yaw_deg = 3.0` (`[P]`/`[E]`), crosswind push/yaw moment, DRS flap travel time (`0.15 s` open / `0.10 s` close `[E]`), ride-height floor sensitivity (`floor_share = 0.6`), and PR #8 `FRONT_SHIFT = 0.29` dirty-air balance shift.
- **Gaps**: Ride height, pitch, roll, and yaw are multiplied independently instead of coupled; no front-wing ground proximity/aeroelastic flex; wake does not drift with crosswind; no side-by-side bow-wave / suction effect.
- **Upgrades (opt-in)**:
  1. **Coupled aero map** `C_L(h_front, h_rear, yaw, roll)` `[E]` replacing separable multipliers once pitch-yaw CFD reference points are added.
  2. **Front-wing aeroelastic load shed** `[E]` scaling high-speed drag/downforce ratio (`> 260 km/h`) to match real Monza/Spa straight-line curves.
  3. **DRS stall-recovery hysteresis** `[E]` modeling the brief downforce re-attachment lag after closing the flap into braking zones.
  4. **Crosswind-drifted wake** `[P]` offsetting the wake centreline downstream by `crosswind * t_wake` in `race/wake.py`.
  5. **Side-by-side aerodynamic interaction** `[E]` modeling mild front-wing suction/push when overlapping within `1.5` car widths.

## 2. Engine and Power Unit (`car/condition_kernel.py`, `sim/turbo.py`, `sim/power_unit.py`, `sim/cooling.py`, `sim/engine_age.py`)
- **Current**: `596 kW` ICE `[E]` + `54 kW` MGU-H `[F]`, `0.31 kg/km` race fuel on calibrated car `[M]`, seamless `3 ms` upshift `[R]`, `75 kW` engine braking `[E]`, turbo response lag `[E]`, engine wear degradation across weekend mileage (`sim/engine_age.py`), and opt-in `35 C` dirty-air radiator intake heating (`sim/cooling.py`).
- **Gaps**: Flat peak-power envelope instead of detailed RPM torque curve + `100 kg/h` fuel-flow cap kink at `10,500 rpm`; simplified air-density impact on ICE vs turbo boost map; coolant-only thermal derating without oil/intercooler lag.
- **Upgrades (opt-in)**:
  1. **Full RPM torque curve and fuel-flow cap** `[R]`/`[E]` enforcing `100 kg/h` max flow above `10,500 rpm` with realistic drop-off above `12,500 rpm`.
  2. **Altitude and intake-temp compressor map** `[P]` modeling turbo spool speed rising at high altitude (`MexicoCity`, `Spielberg`) so turbo wastegate/MGU-H load behaves physically.
  3. **Separate oil, coolant, and intercooler thermal lumps** `[E]` with distinct overheating thresholds and lift-and-coast recovery rates.
  4. **Engine mode mixture/ignition maps** `[E]` coupling `save`/`standard`/`push` to both exhaust heat (MGU-H energy) and ICE thermal stress.

## 3. Brakes (`car/condition_kernel.py`, `sim/power_unit.py`, `sim/drivetrain.py`)
- **Current**: Per-axle carbon-carbon disc temperature (`disc_front`, `disc_rear`), cold/hot fade S-curves, configurable front/rear bias (`0.40..0.80`), brake migration (`+-0.10`), BBW lag (`response_s`), and BBW fault modes (`stuck`, `lost`, `bypass`).
- **Gaps**: Single temperature per axle (no left/right split when turning or riding dirty air); no brake-duct cooling sensitivity or glazing recovery; lock-up loss (`slide_loss`) is off because current rule/keyboard drivers use full-pedal braking.
- **Upgrades (opt-in)**:
  1. **4-corner carbon-carbon disc thermal model** (`FL, FR, RL, RR`) `[P]`/`[E]` coupled to wheel speed, brake-duct opening, and dirty-air wake heating.
  2. **Cold glazing and high-temp oxidation wear** `[E]` degrading friction coefficient transiently below `250 C` and permanently above `1000 C`.
  3. **Load-linked per-wheel lock-up trigger** `[P]` comparing requested corner brake torque against `mu * Fz * R_wheel` from `sim/wheels.py` and feeding `sim/flat_spots.py` (enable `slide_loss > 0` once RL drivers modulate pedals).

## 4. Tyres (`car/compounds.py`, `car/condition_kernel.py`, `sim/wheels.py`, `sim/pressure.py`, `sim/flat_spots.py`, `sim/weather.py`)
- **Current**: 2025 `C1..C6` compounds with circuit nominations `[R]`, 2-lump thermal model (surface/core), thermal ageing + wear cliff, graining, 4-wheel load transfer and wear split (`sim/wheels.py`), opt-in `split_yaw`, pressure growth (`sim/pressure.py`), flat spots (`sim/flat_spots.py`), wet crossovers fitted to Pirelli `[R]`, and post-warmup `tyre_plans.py` (Bug Hunt #6 fixed today).
- **Gaps**: Shared `IDEAL_TEMP = 101.0 C` across all 6 compounds; no combined-slip Pacejka curve or explicit load sensitivity; no tyre relaxation length; no carcass-to-rim heat exchange from brake discs; `SMOOTH` circuits (`Monza`, `MexicoCity`) still show `70+` lap lives before cliff in `tools/check_tyres.py`.
- **Upgrades (opt-in)**:
  1. **Compound-specific optimal temperature windows** `[E]` (e.g., softer compounds peak `3 to 6 C` cooler with sharper overheating drop-off than `C1`/`C2`).
  2. **Load-sensitive combined-slip friction ellipse** `[P]` (`mu ~ Fz^-b`, `b ~ 0.12..0.20 [E]`) replacing linear load-to-grip scaling.
  3. **Tyre relaxation length** `[P]` adding first-order lag (`tau = L_relax / max(v, v_min)`) on lateral and longitudinal force buildup for realistic turn-in feel.
  4. **3-layer thermal model with brake-rim radiation** `[P]` (tread surface, carcass bulk, rim/gas temperature feeding `sim/pressure.py`).
  5. **Refit `SMOOTH`-circuit wear/ageing cliff** against all 12 real races in `tools/check_tyres.py`, plus optional Lusail `25`-lap max-stint rule `[R]`.
  6. **Drying-line inter/wet overheating** `[E]` penalizing treaded tyres rapidly when `water < 0.05 mm` and road temp `> 25 C`.

## 5. Chassis and Mass Properties (`car/dynamic.py`, `sim/ride.py`, `sim/wheels.py`, `sim/damage.py`)
- **Current**: Static CG height/distribution, constant yaw/pitch inertia, symmetric front-wing/floor damage (`sim/damage.py`), and suspension wear from kerbs.
- **Gaps**: Burning `100 kg` of fuel changes mass only, not CG height, fore/aft balance, or inertia; front-wing endplate / floor-edge damage does not introduce asymmetric yaw/roll pull.
- **Upgrades (opt-in)**:
  1. **Fuel-dependent CG and inertia tensor** `[P]` lowering CG height and updating `I_xx`, `I_yy`, `I_zz` continuously as fuel drains (`~110 kg -> 2 kg`).
  2. **Asymmetric damage aero/balance pull** `[E]` splitting nose/floor damage into left/right halves so losing a left endplate adds left-side lift loss and slight steering pull.
  3. **Chassis torsional compliance coupling** `[E]` blending front/rear roll-moment distribution slightly under peak lateral load.

## 6. Suspension and Ride Height (`sim/ride.py`, `sim/wheels.py`, `sim/road_bumps.py`, `track/bumps.py`)
- **Current**: 2-axle spring/damper/heave model with 10 substeps, kerb climb, plank contact friction, optional porpoising flow-lag (`RideParams.porpoising`, off by default), and wave-based circuit roughness (`track/bumps.py`).
- **Gaps**: No independent 4-corner spring/damper + front/rear ARB + heave-element model; symmetric bump/rebound damping; no anti-dive/anti-squat geometry; no dynamic camber gain; bumps are uniform waves rather than mapped corner bumps.
- **Upgrades (opt-in)**:
  1. **4-corner + heave + ARB suspension solver** `[P]` unifying `Ride` and `Wheels` so single-wheel kerbs excite both roll and heave physically.
  2. **Asymmetric bump/rebound damping and progressive bump stops** `[P]` preventing bottoming spikes on high-speed compression (`Eau Rouge`, `Copse`, `130R`).
  3. **Anti-dive and anti-squat pitch ratios** `[P]` reducing nose dive under braking and stabilizing ground-effect floor height.
  4. **Dynamic camber gain curve** `[P]` linking suspension travel and body roll to effective contact-patch grip.
  5. **Wheel-hop / kerb unload limit** `[P]` clamping vertical load cleanly to zero when airborne with realistic re-contact damping.
  6. **Mapped real-circuit bump locations** `[M]`/`[E]` replacing uniform sinusoidal waves once public telemetry/scan data is available.

## 7. Transmission and Differential (`sim/drivetrain.py`, `car/dynamic.py`, `sim/wheels.py`, `race/starts.py`)
- **Current**: Measured 8-gear ratios `[M]`, `3 ms` seamless upshift `[R]`, `75 kW` engine braking `[E]`, opt-in `slide_loss`, reaction + clutch launch model (`race/starts.py`).
- **Gaps**: No per-wheel rotational inertia or angular speed (`omega_fl..rr`); no limited-slip differential torque split between `RL` and `RR`; no downshift rev-matching/blipping stability disturbance.
- **Upgrades (opt-in)**:
  1. **Per-wheel angular velocity states (`omega_fl..rr`) and true slip ratios (`kappa`)** `[P]` enabling natural traction/brake modulation and split-mu response without heuristic `slide_loss`.
  2. **Electronic differential map** `[P]`/`[E]` with separate entry (coast), mid (throttle), and exit locking percentages controlling corner-entry stability vs exit traction.
  3. **Clutch bite-point and thermal slip** `[E]` expanding `race/starts.py` for launch wheelspin and anti-stall recovery.
  4. **Downshift engine-braking torque pulse** `[E]` modeling rear-axle lock tendency on aggressive downshifts.

## 8. Battery and Electric Deployment / ERS (`car/condition_kernel.py`, `sim/power_unit.py`, `sim/energy_plan.py`)
- **Current**: `4 MJ` ES capacity and lap deploy limit `[R]`, `2 MJ` MGU-K harvest limit `[R]`, `mguh_direct` direct turbine-to-motor feed `[R]`/`[F]`, `mguh_direct_power` telemetry, `Budget.update` with `INCOME_SMOOTH = 0.5` damping (fixed today, `0.0263` 9-lap charge oscillation), and player-selectable `race`/`deploy`/`harvest` modes.
- **Gaps**: No battery cell internal resistance or thermal derating; fixed `KEPT_CHARGE = 0.6` target regardless of race battle state; no speed-dependent straight-line deployment clipping; no 2026 regulation preset.
- **Upgrades (opt-in)**:
  1. **Battery thermal and internal-resistance model** `[P]` (`I^2 * R` losses reducing round-trip efficiency and tapering power above cell temp limit).
  2. **Speed-dependent deployment clipping** `[R]`/`[E]` tapering MGU-K deploy near end of long straights (`Monza`, `Baku`, `Spa`) when lap deploy quota is tight.
  3. **Tactical SOC budgeting** `[E]` allowing `RaceDrivers` to harvest toward `0.85` before planned DRS attacks or defend down to `0.25` when threatened, instead of fixed `KEPT_CHARGE = 0.6`.
  4. **2026 Power Unit preset** `[R]` (`350 kW` MGU-K, no MGU-H, active aero X/Z mode) as a separate opt-in car entry without altering `f1-2025-calibrated`.

## 9. Track Geometry, Surface, and Validation Gates (`track/`, `sim/runoff.py`, `validate_corners.py`)
- **Track accuracy first**: Ideal laps on Spielberg, Monza, and Spa are still `1.4% to 2.6%` slower than real laps, while slow corners at Sakhir, Baku, Singapore, and Jeddah are `9% to 23%` too fast (`FEATURES.md`). Better non-OpenF1-snapped road widths/curvatures yield higher realism gains than retuning grip constants.
- **Runoff fidelity**: Add wet grass/gravel friction and gravel bogging depth in `sim/runoff.py`.
- **Mandatory validation gate for every subsystem change**:
  1. `tests/test_simple_car_unchanged.py` passes (bit-identical `f1` and `f1-2025`).
  2. Corner-by-corner OpenF1 speed/gear/pedal trace check (`validate_corners.py`, `validate_traces.py`).
  3. `tools/check_tyres.py` passes on all 12 measured races for any tyre/thermal edit.
  4. 64-car throughput benchmark stays `>= 25,000` car-steps/s and `<= 25%` slowdown vs default baseline.
  5. 16-car 3-circuit race event log (`tools/race_event_log.py` on Monza, Spielberg, Silverstone) confirms contacts and retirements do not spike.
