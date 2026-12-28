"""Parameters of the race-condition model (tyres, brakes, fuel, ERS), 2022-2025 rules.

Real Pirelli compound models are NOT public. Pirelli no longer even publishes temperature windows
per compound [5]. Every compound number here is an estimate tuned to give believable races.

Sourced figures
  [1] race fuel 110 kg; car without fuel 798 kg (2022-24)  gpfans.com "How much does a Formula 1 car weigh in 2024"
  [2] fuel flow 100 kg/h, MGU-K 120 kW, 4 MJ/lap deployed,
      2 MJ/lap recovered by the MGU-K                      mercedesamgf1.com "F1 W15 technical specifications"
  [3] MGU-H energy to the store is not limited             global.honda "Powertrain MGU-H MGU-K"
  [4] tyre mass without rim 9.5 kg front, 11.5 kg rear     motorsport.com "Insider's guide: F1's tyre rules"
  [5] working range = where grip is within 3% of its peak,
      about 30 C wide                                      pirelli.com "Seeing through the window"
  [6] blanket limit 70 C front and rear since 2023         the-race.com "What looming blanket ban means for F1"
  [7] carbon disc about 400 C before a stop, up to 1200 C  autosport.com "The ultra-light material behind..."
  [8] carbon friction falls sharply under about 200 C      motogp.com "Why do MotoGP bikes use carbon brakes?"
  [9] disc diameter 328 mm front, 280 mm rear              jalopnik.com "Every Formula 1 team runs Brembo brakes"
  [10] intermediates heated to 60 C at most, wets not at all  fia.com "2024 Japanese Grand Prix - Pirelli Preview"
  [11] cold tyres outside their working range grain            pirelli.com "It's graining men!"
  [12] the MGU-H can power the MGU-K directly, which adds to
      the 33 s a lap from the store                        motorsport.com "Insider's guide: F1's engine rules"

Everything marked "estimate" below is a guess. "Tuned" means an estimate chosen so that the
synthetic Spielberg lap in tests/condition_lap.py gives sensible temperatures and stint lengths.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass, fields

import numpy as np

SOFT, MEDIUM, HARD, INTERMEDIATE, WET = range(5)
COMPOUNDS = {"soft": SOFT, "medium": MEDIUM, "hard": HARD, "intermediate": INTERMEDIATE, "wet": WET}

Axles = tuple[float, float]               # front, rear
PerCompound = tuple[float, float, float, float, float]  # soft, medium, hard, intermediate, wet


@dataclass(frozen=True)
class ConditionParams:
    neutral: bool = False  # True: every multiplier is exactly 1, no ERS, nothing changes

    # Surroundings
    air_temp: float = 25.0    # C, estimate
    road_temp: float = 40.0   # C, estimate

    # Tyre heat. Surface and core are two lumps per axle (both tyres together).
    tyre_heat_share: float = 0.8                         # friction heat kept by the tyre, estimate
    surface_heat_capacity: Axles = (4500.0, 5900.0)      # J/K, outer 1.5 mm of tread, estimate
    core_heat_capacity: Axles = (15000.0, 18000.0)       # J/K, about 45% of the mass [4] (belt, inner tread), estimate
    surface_core_conductance: Axles = (150.0, 200.0)     # W/K, estimate
    tyre_still_cooling: Axles = (10.0, 13.0)             # W/K at zero speed, estimate
    tyre_air_cooling: Axles = (3.7, 9.9)                 # W/K per (m/s)^0.8, tuned; flat plate gives 13, 17
    tyre_road_conductance: Axles = (60.0, 80.0)          # W/K, estimate
    # Heat that a rolling tyre makes inside itself by flexing, W = flex_still * v + flex_air * v^3: a share of load times speed,
    # with the load as weight plus downforce. Off while 0; car/compounds.py has numbers for the 2025 tyres.
    flex_still: Axles = (0.0, 0.0)                       # W per m/s
    flex_air: Axles = (0.0, 0.0)                         # W per (m/s)^3
    blanket_temp: float = 70.0                           # C [6]
    intermediate_blanket_temp: float = 60.0              # C [10]; wets get no blanket and start at air temperature

    # Grip against temperature: floor + (1 - floor) / (1 + sharpness * error^2)
    surface_weight: float = 0.5                          # surface share of the grip temperature, estimate
    ideal_temp: PerCompound = (96.0, 100.0, 104.0, 65.0, 55.0)  # C, estimate; a dry road overheats the treaded two
    ideal_shift: Axles = (0.0, 0.0)                      # C that each axle's best grip lies above that temperature
    temp_grip_floor: float = 0.6                         # estimate
    temp_sharpness: float = 3.6e-4                       # 1/K^2, gives 3% loss at 15 C from ideal [5]
    compound_grip: PerCompound = (1.015, 1.0, 0.985, 0.95, 0.90)  # about 0.5 s a lap per slick step, estimate

    # Grip that only a new tyre has, share of its compound_grip, and the wear that takes away all but 1/e of it. Off while 0;
    # car/compounds.py has numbers for the 2025 tyres.
    fresh_grip: PerCompound = (0.0, 0.0, 0.0, 0.0, 0.0)
    fresh_wear: float = 0.02

    # Wear: 0 is new, 1 is the end of a normal stint
    wear_energy: Axles = (31.5e6, 63.0e6)                # J of friction to wear out a medium, tuned (25 laps)
    # Stints of 15, 25, 40 laps; 12 and 6 for the treaded tyres on a dry road, before overheating. Estimate
    wear_rate: PerCompound = (25 / 15, 1.0, 25 / 40, 25 / 12, 25 / 6)
    hot_wear: float = 3.0                                # extra wear multiple when far too hot, estimate
    hot_wear_start: float = 40.0                         # C above ideal where half of it applies, estimate
    hot_wear_width: float = 10.0                         # C, estimate
    wear_grip_loss: float = 0.038                        # grip lost by wear 1, tuned to 0.03-0.12 s a lap
    cliff_grip_loss: float = 0.08                        # further loss once worn out, estimate
    cliff_wear: float = 1.3                              # wear at which half the cliff has come, estimate

    # Water on the road, for the `wetness` input of Condition.step: 0 dry, 1 thoroughly wet
    water_cooling: float = 3.0                           # extra heat flow into a wet road, times the dry one, estimate
    wet_wear_share: float = 0.3                          # wear on a thoroughly wet road as a share of dry, estimate

    # Graining: 0 clean, 1 fully torn. Sliding on a cold core tears the surface; sliding on a warm one cleans it [11].
    # The mechanism is published, the numbers are not. Off while grain_growth is 0; GRAIN_GROWTH is a first guess.
    grain_growth: float = 0.0                            # per unit of friction energy over wear_energy
    grain_rate: PerCompound = (1.3, 1.0, 0.7, 1.0, 1.0)  # softer rubber tears more easily, estimate
    grain_healing: float = 12.0                          # cleaning when warm, same unit: gone in some laps, estimate
    grain_start: float = 25.0                            # C of core below ideal where tearing starts to win, estimate
    grain_width: float = 4.0                             # C, estimate
    grain_grip_loss: float = 0.05                        # grip lost when fully grained, estimate

    # Carbon discs, one lump per axle (two discs)
    disc_heat_capacity: Axles = (4500.0, 3000.0)         # J/K, 1.5 and 1.0 kg discs at 1500 J/kgK, estimate
    disc_still_cooling: Axles = (10.0, 7.0)              # W/K at zero speed, estimate
    disc_air_cooling: Axles = (4.6, 2.0)                 # W/K per (m/s)^0.8, tuned
    disc_radiation: Axles = (1.13e-8, 0.8e-8)            # W/K^4, emissivity 0.8 x area from [9], estimate
    disc_start_temp: float = 400.0                       # C [7]
    cold_brake_loss: float = 0.45                        # torque lost by a cold disc, estimate
    cold_brake_temp: float = 250.0                       # C, half of the loss, estimate guided by [8]
    cold_brake_width: float = 40.0                       # C, estimate
    hot_brake_loss: float = 0.3                          # torque lost by an overheated disc, estimate
    hot_brake_temp: float = 1100.0                       # C, half of the loss, estimate guided by [7]
    hot_brake_width: float = 50.0                        # C, estimate

    # Mass and fuel
    dry_mass: float = 798.0                              # kg with driver, no fuel [1]
    max_fuel: float = 110.0                              # kg [1]
    max_fuel_flow: float = 100.0                         # kg/h [2]
    fuel_taper: float = 0.02                             # kg, power fades below this, smoothing choice
    engine_power: float = 550.0e3                        # W at full flow, engine only, estimate

    # ERS
    mguk_power: float = 120.0e3                          # W [2]
    deploy_limit: float = 4.0e6                          # J per lap out of the store [2]
    harvest_limit: float = 2.0e6                         # J per lap MGU-K into the store [2]
    store_capacity: float = 4.0e6                        # J usable, estimate
    mguk_efficiency: float = 0.95                        # each way, estimate
    mguh_power: float = 40.0e3                           # W into the store at full engine power, estimate (no cap [3])
    ers_taper: float = 60.0e3                            # J, power fades this close to a limit, smoothing choice

    # Thermal degradation: rubber changed for good by heat. Not wear (rubber gone), not the temperature of the moment
    # (comes back). Off while ageing_rate is 0; car/compounds.py has numbers for the 2025 tyres.
    ageing_rate: PerCompound = (0.0, 0.0, 0.0, 0.0, 0.0)  # 1/s at the ideal temperature
    ageing_doubling: float = 10.0                        # C hotter for twice the rate, usual rule for rubber cure, estimate
    ageing_grip_loss: float = 0.10                       # grip lost by a tyre aged through and through, estimate

    # Share of the MGU-H's power that may go straight to the MGU-K. The rules allow all of it, outside deploy_limit
    # [12]. 0 sends everything through the store, as drivers were trained. See matched_engine in sim/wearing.py.
    mguh_direct: float = 0.0

    def __post_init__(self):
        for f in fields(self):
            self._check_field(f)
        for name in SHARES:
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be at most 1")
        brake_loss = self.cold_brake_loss + self.hot_brake_loss
        wear_loss = MAX_WEAR * self.wear_grip_loss + self.cliff_grip_loss + self.grain_grip_loss
        if brake_loss >= 1 or wear_loss >= 1:
            raise ValueError("combined losses must leave some grip")

    def _check_field(self, f) -> None:
        values = np.atleast_1d(np.asarray(getattr(self, f.name), dtype=float))
        shape = SHAPES.get(f.type, (1,))
        if values.shape != shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{f.name} needs {shape[0]} finite number(s)")
        if f.name not in ("air_temp", "road_temp", "fresh_grip", "ideal_shift") and np.any(values < 0):
            raise ValueError(f"{f.name} must not be negative")
        if f.name == "fresh_grip" and np.any(values <= -1):
            raise ValueError("fresh_grip must leave some grip: above -1")
        if f.name in DIVISORS and np.any(values == 0):
            raise ValueError(f"{f.name} must be above zero")

    def record(self) -> np.ndarray:
        """The same numbers as a one-row structured array for the compiled code."""
        return np.array([astuple(self)], dtype=PARAM_DTYPE)


MAX_WEAR = 2.0  # wear stops counting here: the tyre is long past use
GRAIN_GROWTH = 25.0  # suggested grain_growth: one lap on a cold medium grains it about half, estimate
SHARES = ("tyre_heat_share", "surface_weight", "temp_grip_floor", "mguk_efficiency",
          "wet_wear_share", "grain_grip_loss", "ageing_grip_loss", "mguh_direct")
DIVISORS = {
    "surface_heat_capacity", "core_heat_capacity", "wear_energy", "hot_wear_width", "cliff_wear",
    "disc_heat_capacity", "cold_brake_width", "hot_brake_width", "fuel_taper", "mguk_efficiency", "ers_taper",
    "grain_width", "ageing_doubling", "fresh_wear",
}
SHAPES = {"Axles": (2,), "PerCompound": (5,)}
PARAM_DTYPE = np.dtype([(f.name, "f8", SHAPES.get(f.type, ())) for f in fields(ConditionParams)])
