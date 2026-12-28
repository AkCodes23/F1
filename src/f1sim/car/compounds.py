"""The six slicks Pirelli made for 2025, and which three came to each circuit.

    p = for_circuit("Sakhir", matched_engine(car))     parameters for Condition or Wearing, with that car's engine
    compounds_at("Sakhir")                             ("C3", "C2", "C1"): soft, medium, hard

`soft`, `medium` and `hard` stay the names of what was brought, so the C3 is the soft in Sakhir and the hard in Monza.
Nothing uses this unless asked to. tools/check_tyres.py compares the result with published figures.

Marks: [R] published, [F] fitted to published figures or to measured race laps, [E] estimate.
  nominations, pressures [R]: FIA "Event Notes - Pirelli Preview" of each 2025 round,
      fia.com/system/files/decision-document/2025_<name>_grand_prix_-_event_notes_-_pirelli_preview.pdf
      The eight circuits from Shanghai on rest on web pages instead: nominations [R] from formula1.com ("What tyres will the teams
      and drivers have for the 2025 ... Grand Prix?") and Pirelli's previews; pressures as said beside each entry.
      Where a pressure was changed during the weekend, the last one counts.
  grip steps [F] to the gaps that Pirelli gave after practice (sources in realism/tyres.py), but the C1's to races: in Sakhir,
      Suzuka and Catalunya it was 0.05 to 0.1 s a lap slower than the next tyre measured. Practice said 0.9 s; both cannot hold.
      In a race every softer tyre gains less than in practice (22 gaps [M], RACE_PACE there: 0.22 s a step, simulated 0.34). Steps
      between the two came nearer to the races (0.23 for 0.28 s) but lost the practice gaps (7 misses for 3) and chose no better
      strategies, so they were left: one grip per tyre cannot give both.
  wear, ageing, road [F] to the seconds lost per lap of age in 20 dry races of 2023 to 2025 (RACES in realism/tyres.py;
      tools/check_tyres.py lists what still misses). How compounds differ is one law, fitted to 12 of them; it held in the 8 added
      later (loss a third higher per step, 1.34 real and 1.30 simulated).
      Nothing known beforehand explains the differences between circuits: not friction, temperature or lap length of the simulated tyres, not
      the wording of Pirelli's previews, not its abrasion rating from 1 to 5 (docs/CALIBRATION.md, "Tyre life"). So each circuit has a
      factor of its own from tools/fit_tyre_roads.py. It stands for all that the road, the set-up and the drivers of that race
      did to the tyres, not for a measured roughness. Where no race was measured (Melbourne, Silverstone, Spa) expect an error of 0.02 s a lap,
      and 0.09 on a road like Sakhir's.
  abrasion: three classes read from the wording of Pirelli's previews [E], the step between them [F]. Only those three circuits rest on it.
One ideal temperature for all six is the simplest choice [E]. Pirelli last published working ranges for the tyres of 2019: C1 110-140 C,
C2 110-135, C3 105-135, C4 90-120, C5 85-115 [R, pitpass.com/63916]. Moving the ideals apart like the middles of those ranges, fully or by
60%, made the pace gaps between circuits worse (scatter 0.33 and 0.16 for 0.10 s) and the losses no better; by 30% changed nothing. Tried again on the
car of 2026-12-23 with the roads fitted anew each time: worse at 30, 60 and 100% (docs/CALIBRATION.md, "One best temperature").
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from .condition_params import ConditionParams

C1, C2, C3, C4, C5, C6 = range(1, 7)


@dataclass(frozen=True)
class Slick:
    grip: float        # share of the C3's [F]; C6 rests on a general remark
    wear: float        # wear per joule, 1 is worn out by WEAR_ENERGY on normal asphalt [F]
    grain: float       # how easily it grains, share of the C3's [E]
    ageing: float      # 1/s of thermal degradation at its ideal temperature on normal asphalt [F]


SLICKS = (  # between compounds wear and ageing follow one fitted law: the first estimates to the power 0.68
    Slick(0.970, 0.57, 0.6, 1.13e-4),
    Slick(0.979, 0.67, 0.8, 1.42e-4),
    Slick(1.000, 0.81, 1.0, 1.81e-4),
    Slick(1.007, 0.92, 1.1, 2.27e-4),
    Slick(1.029, 1.09, 1.3, 3.09e-4),
    Slick(1.034, 1.38, 1.5, 4.23e-4),
)
IDEAL_TEMP = 94.0                      # C, dry tyres [E]; with the cooling of ConditionParams the 16 circuits average this
IDEAL_SHIFT = (-7.0, 7.0)               # C, front and rear [E]: their averages over the circuits are 87 and 100, in real treads 21 C apart; teams set up each axle for its own
WEAR_ENERGY = (90.0e6, 180.0e6)        # J, the unit of Slick.wear

# Heat of these tyres, both of an axle together. The thin tread that a camera sees swings by 60 to 90 C within a lap, the inside by a few.
# Capacities [R]: 0.5 kg of tread at 2.4 kJ/kgK, 9.5 and 11.5 kg of carcass at 1.6, the model of an F1 tyre in W. J. West, "Optimal tyre management
# for a Formula One car" (University of Pretoria), table B.1. Link and cooling [F] to the tread temperatures measured on a real car over a lap of Catalunya, figure 3.11
# there; the cooling came out like that of a flat plate (13 and 17). Flexing: 1.2% of load times speed [E]; without it the inside is
# never warmer than the average tread, and in real tyres it is (docs/CALIBRATION.md, "Heat of the tyres").
TREAD_HEAT = dict(
    surface_heat_capacity=(2400.0, 2400.0), core_heat_capacity=(30400.0, 36800.0),
    surface_core_conductance=(660.0, 770.0), tyre_air_cooling=(12.6, 18.0),
    flex_still=(45.0, 55.0), flex_air=(0.025, 0.032),
)

# Intermediate and wet, share of the medium's on a dry road [F]: on this car intermediates then take over from slicks at 111% of the dry lap time
# and wets from them at 118%, mean of eight circuits; Pirelli says 110 to 112 and 118 (sim/weather.py). ConditionParams was fitted on "f1-2025"
TREADED_GRIP = (0.98, 0.93)

# What a softer tyre gains is partly gone after a lap or two: practice gives 0.3 to 0.7 s a step, races 0.22 from the third lap on
FRESH_SHARE = 0.5                      # of the step in grip [F]
FRESH_WEAR = 0.02                      # wear on a road of factor 1 that takes away all but 1/e of it, a lap or two [E]

AGEING_DOUBLING = 23.4                 # C hotter for twice the ageing [F]; 10 C, as in rubber cure, left tyres new on a cold night

SMOOTH, NORMAL, ROUGH = 0.59, 1.0, 1.69  # loss on that asphalt: classes [E], step [F]
# The 2025 tyres were made to grain less, and Baku, Monza and Suzuka saw almost none: a third of GRAIN_GROWTH, and only
# with a core this many C below the ideal temperature [E]
GRAIN_GROWTH_2025, GRAIN_START_2025 = 8.0, 25.0


@dataclass(frozen=True)
class Circuit:
    slicks: tuple[int, int, int]         # soft, medium, hard [R]
    abrasion: float                      # class [E]
    start_psi: tuple[float, float]       # lowest allowed cold, front and rear [R]
    running_psi: tuple[float, float]     # lowest expected once stable on the road [R]
    measured: float = 1.0                # loss in the real race against that of the class [F]; 1 where none was measured

    @property
    def road(self) -> float:
        """How fast tyres are used up here, by wear and by heat alike."""
        return self.abrasion * self.measured


CIRCUITS = MappingProxyType({
    "Melbourne": Circuit((C5, C4, C3), NORMAL, (25.5, 22.0), (28.0, 24.5)),
    "Suzuka": Circuit((C3, C2, C1), NORMAL, (24.5, 23.5), (26.5, 25.5), 0.908),
    "Sakhir": Circuit((C3, C2, C1), ROUGH, (23.0, 21.0), (24.5, 22.5), 1.601),
    "Jeddah": Circuit((C5, C4, C3), SMOOTH, (25.5, 21.5), (28.0, 24.0), 1.285),
    "Monaco": Circuit((C6, C5, C4), SMOOTH, (20.0, 19.0), (21.5, 20.5), 0.889),
    "Catalunya": Circuit((C3, C2, C1), ROUGH, (26.0, 22.0), (28.0, 24.0), 1.038),
    "Montreal": Circuit((C6, C5, C4), SMOOTH, (23.5, 20.5), (25.0, 22.0), 1.082),
    "Spielberg": Circuit((C5, C4, C3), ROUGH, (22.5, 20.0), (25.0, 22.5), 1.344),
    "Silverstone": Circuit((C4, C3, C2), NORMAL, (26.5, 23.5), (28.5, 25.5)),
    "Spa": Circuit((C4, C3, C1), NORMAL, (26.5, 24.5), (28.5, 26.5)),
    "Budapest": Circuit((C5, C4, C3), NORMAL, (22.0, 20.0), (24.0, 22.0), 0.737),
    "Monza": Circuit((C5, C4, C3), SMOOTH, (25.5, 23.5), (27.5, 25.5), 1.008),
    "Baku": Circuit((C6, C5, C4), SMOOTH, (27.0, 26.0), (28.5, 27.5), 1.089),
    "Singapore": Circuit((C5, C4, C3), NORMAL, (22.0, 20.0), (23.5, 21.5), 0.543),
    "Austin": Circuit((C4, C3, C1), NORMAL, (24.0, 22.0), (26.5, 24.5), 0.579),
    "YasMarina": Circuit((C5, C4, C3), NORMAL, (23.5, 21.5), (26.0, 24.0), 1.312),
    # Start [R, read from a copy of the FIA notes, issue B, and racefans.net]; they were 1 psi lower until Friday.
    # Resurfaced in 2024, "smoother than most others"
    "Shanghai": Circuit((C4, C3, C2), SMOOTH, (27.5, 24.0), (28.5, 25.5), 1.302),
    # Pressures [E] of Spielberg, the other thin air with these wings. "Very smooth"
    "MexicoCity": Circuit((C5, C4, C2), SMOOTH, (22.5, 20.0), (25.0, 22.5), 1.556),
    # Start from a forum post on Pirelli's graphic, not checked against it; running [E]. Resurfaced in 2024, "very smooth"
    "SaoPaulo": Circuit((C4, C3, C2), SMOOTH, (25.0, 23.0), (27.0, 25.0), 2.852),
    # Pressures [E] of Montreal, the same three tyres at low loads. "Less abrasive than average"
    "Imola": Circuit((C6, C5, C4), SMOOTH, (23.5, 20.5), (25.0, 22.0), 1.856),
    # Start [R, the-race.com]; 28 and 23.5 until Friday; running [E]. No wording on the asphalt of 2023, so NORMAL.
    # Pirelli allowed no set more than 25 laps here in 2025 [R, formula1.com]: the race of 57 laps needed two stops. Not simulated
    "Lusail": Circuit((C3, C2, C1), NORMAL, (29.0, 24.5), (30.0, 25.5), 0.393),
    # Pressures [E] of Jeddah, the same three tyres on a smooth, fast road. "Very smooth"
    "Miami": Circuit((C5, C4, C3), SMOOTH, (25.5, 21.5), (28.0, 24.0), 1.759),
    # Start from a forum post that read Pirelli's graphic, not checked against it; running [E]: little rise in the cold.
    # "Quite smooth" (Pirelli before the race of 2023)
    "LasVegas": Circuit((C5, C4, C3), SMOOTH, (28.0, 26.0), (29.5, 27.5)),
    # Pressures [E] of Suzuka, as much downforce and load. Roughness "average"
    "Zandvoort": Circuit((C4, C3, C2), NORMAL, (24.5, 23.5), (26.5, 25.5), 0.89),
})


def _circuit(name: str) -> Circuit:
    if name not in CIRCUITS:
        raise KeyError(f"no 2025 tyres known for {name}; known are {', '.join(CIRCUITS)}")
    return CIRCUITS[name]


def compounds_at(name: str) -> tuple[str, str, str]:
    """Names of the soft, medium and hard tyre of a circuit."""
    return tuple(f"C{number}" for number in _circuit(name).slicks)


def for_circuit(name: str, base: ConditionParams = ConditionParams(), slicks: tuple[int, int, int] | None = None,
                road: float | None = None) -> ConditionParams:
    """`base` with the tyres and the asphalt of a circuit. Engine, weather and, but for their grip, the two wet tyres stay those of `base`.
    `slicks`: other soft, medium and hard than those of 2025, as (C5, C4, C3); for races of earlier years.
    `road`: another factor for the asphalt than Circuit.road, for tools/fit_tyre_roads.py.

    Grip is a share of the medium's, whichever compound that is: the grip of the car was measured on what each circuit got,
    and the treaded tyres were fitted against a medium of 1.
    """
    circuit = _circuit(name)
    road = circuit.road if road is None else road
    rubber = [SLICKS[number - 1] for number in slicks or circuit.slicks]
    longer = WEAR_ENERGY[0] / base.wear_energy[0]  # wear counts in this unit for all five tyres; the wet ones must not gain by it

    steps = [tyre.grip / rubber[1].grip - 1.0 for tyre in rubber]

    def slots(field: str, values) -> tuple[float, ...]:
        return tuple(values) + getattr(base, field)[len(rubber):]

    return replace(
        base,
        compound_grip=(*(1.0 + (1.0 - FRESH_SHARE) * step for step in steps), *TREADED_GRIP),
        fresh_grip=slots("fresh_grip", (FRESH_SHARE * step / (1.0 + (1.0 - FRESH_SHARE) * step) for step in steps)),
        fresh_wear=FRESH_WEAR * road,
        ideal_temp=slots("ideal_temp", (IDEAL_TEMP for _ in rubber)),
        wear_rate=(*(tyre.wear * road for tyre in rubber), *(rate * longer for rate in base.wear_rate[len(rubber):])),
        grain_rate=slots("grain_rate", (tyre.grain for tyre in rubber)),
        ageing_rate=slots("ageing_rate", (tyre.ageing * road for tyre in rubber)),
        ageing_doubling=AGEING_DOUBLING,
        grain_growth=GRAIN_GROWTH_2025,
        grain_start=GRAIN_START_2025,
        wear_energy=WEAR_ENERGY,
        ideal_shift=IDEAL_SHIFT,
        **TREAD_HEAT,
    )
