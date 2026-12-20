"""Published facts about the 24 circuits of 2025. The corrected car's races take the altitude from here, nothing else.

Every fact names its source. What was not found is None or missing: a gap is not a zero, and no entry for a corner does
not mean that the corner is flat, narrow or lined with grass. Looked up 2026-12-20 on ordinary web pages.

Altitude, one figure per circuit, with `altitude_of` saying what the figure really belongs to:
  "circuit"  the circuit itself or the airfield it was built on
  "nearby"   the town, suburb, island or airfield beside it; the road may lie higher or lower
  "estimate" [E] no published figure was found
`altitude_error_m` is always an estimate [E]. 100 m of altitude are worth about 1.2% of air density.
For the air: sim.weather.Weather(altitude=FACTS[name].altitude_m).
The eight circuits of catalog_v2 that came last have only an altitude, from one collection of circuit outlines. On the other 16 that
collection lies 0 to 93 m from the figures here, on 15 of them within 61 m, hence their error. No pit times or corners were
looked up for them: the real lane times that their pit lanes were checked against are in tests/test_real_pitlanes.py.

Do not take altitudes from column z of data/reference: it is not height above the sea everywhere. It reads 48 m at Monaco's
harbour and -24 m on Yas Island. It may be measured from another zero, such as GPS height [E].
Only its differences along a lap are used (data/tracks_v2).

Side, course, length and limit lines of the pit lanes are measured, not published: data/pit_lanes.
"""
from __future__ import annotations

from dataclasses import dataclass

ALTITUDE_OF = ("circuit", "nearby", "estimate")
KINDS = ("banking", "width", "width change", "run-off")


@dataclass(frozen=True)
class Source:
    url: str
    read: bool = True  # False: only the search engine's summary was seen, because the page could not be opened or lacks it


@dataclass(frozen=True)
class CornerFact:
    """What is published about one place on a circuit. `where` uses the source's own name or number for the corner."""
    kind: str
    where: str
    text: str
    source: Source
    value: float | None = None  # degrees of banking, or metres of width or of change in width

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.kind != "run-off" and self.value is None:
            raise ValueError(f"a {self.kind} needs a value")


@dataclass(frozen=True)
class CircuitFacts:
    altitude_m: float
    altitude_of: str
    altitude_error_m: float          # [E] how far the road's mean altitude may be from the figure
    altitude_source: Source | None   # None for an estimate
    # Fastest entry in the "Time" column of formula1.com's 2025 pit stop summary: time in the pit lane, stop included.
    # It is not the time lost against staying out. None where the race's entries are not normal stops.
    pit_visit_s: float | None = None
    pit_race: str | None = None      # its place in the address, see `pit_source`
    pit_loss_s: float | None = None  # published loss against staying out, with a stop of 2.5 s
    pit_loss_source: Source | None = None
    corners: tuple[CornerFact, ...] = ()
    note: str = ""

    def __post_init__(self):
        if self.altitude_of not in ALTITUDE_OF:
            raise ValueError(f"altitude_of must be one of {ALTITUDE_OF}, not {self.altitude_of!r}")
        if (self.altitude_of == "estimate") != (self.altitude_source is None):
            raise ValueError("an altitude needs a source, or the mark 'estimate'")
        if not -500 <= self.altitude_m <= 4000:  # also catches NaN; the range of sim.weather.Weather
            raise ValueError(f"altitude_m must be between -500 and 4000, got {self.altitude_m}")
        if (self.pit_visit_s is None) != (self.pit_race is None):
            raise ValueError("pit_visit_s and pit_race belong together")

    @property
    def pit_source(self) -> str | None:
        """Page with the 2025 pit stops."""
        if self.pit_race is None:
            return None
        return f"https://www.formula1.com/en/results/2025/races/{self.pit_race}/pit-stop-summary"


_F1 = "https://www.formula1.com/en/latest/article/"
_WIKI = "https://en.wikipedia.org/wiki/"
_GEONAMES = "https://www.geonames.org/"
_AUSTRIA = Source("https://motorsportmagazine.com/articles/single-seaters/f1/return-of-the-gravel-trap-why-f1-is-welcoming-them-back")
_TRACK_LIMITS = Source("https://www.motorsport.com/f1/news/f1s-austria-track-limits-solution-deployed-at-silverstone-too/10631374/")
_SPA = Source("https://www.motorsport.com/f1/news/spa-gravel-trap-drivers-return/4893084/")
_COTA = Source("https://www.motorsportweek.com/2024/10/14/cota-makes-circuit-changes-ahead-of-f1-united-states-gp")
_MELBOURNE = Source("https://racingnews365.com/the-five-big-changes-made-to-albert-park-for-2022-australian-gp")
_MONZA = Source("https://www.the-race.com/formula-1/unusual-problem-f1-drivers-monza-track-changes.md")


_OUTLINES = Source("https://github.com/bacinger/f1-circuits")  # property "altitude" of f1-circuits.geojson


def _runoff(where: str, text: str, source: Source) -> CornerFact:
    return CornerFact("run-off", where, text, source)


FACTS: dict[str, CircuitFacts] = {
    "Monza": CircuitFacts(184, "circuit", 10, Source(_GEONAMES + "6954086"), 23.602, "1268/italy", corners=(
        _runoff("first chicane", "narrow gravel strips in the run-off (2024)", _MONZA),
        _runoff("second chicane", "narrow gravel strips in the run-off (2024)", _MONZA))),
    "Silverstone": CircuitFacts(156, "circuit", 10, Source(_WIKI + "RAF_Silverstone"), 28.182, "1277/great-britain", corners=(
        CornerFact("width", "starting grid", "parts such as the starting grid are 17 m wide",
                   Source(_WIKI + "Silverstone_Circuit"), 17.0),
        _runoff("Copse", "gravel only far back in the run-off", _TRACK_LIMITS),
        _runoff("Stowe", "gravel outside, moved 6-8 m closer to the road in places (2024)", _TRACK_LIMITS),
        _runoff("Chapel", "gravel added on the left (2024)", _TRACK_LIMITS)),
        note="the 2025 race was wet, so its pit visits may be slow"),
    "Spa": CircuitFacts(415, "circuit", 35, Source(_GEONAMES + "7535477"), 23.269, "1265/belgium", corners=tuple(
        _runoff(where, "gravel planned in place of asphalt; that it was built was not checked", _SPA)
        for where in ("La Source", "Raidillon", "Les Combes", "Stavelot", "Blanchimont")),
        note="the road itself spans 102 m of height"),
    "Suzuka": CircuitFacts(32, "circuit", 20, Source(_GEONAMES + "8394011"), 22.937, "1256/japan", corners=(
        _runoff("turns 1 to 8", "has gravel traps, moved slightly for 2025; which corners is not said",
                Source("https://www.gpfans.com/en/f1-news/1045851/f1-fia-confirm-japanese-grand-prix-track-changes/")),),
        note="terrain models disagree: 32 m (SRTM3), 21 m (ASTER)"),
    "Melbourne": CircuitFacts(6, "nearby", 5, Source(_WIKI + "Albert_Park,_Victoria"), corners=(
        CornerFact("width change", "turn 3", "widened for 2022", _MELBOURNE, 4.0),
        CornerFact("width change", "turn 6", "widened for 2022", _MELBOURNE, 7.0),
        CornerFact("width change", "approach to turn 11", "widened for 2022", _MELBOURNE, 3.0),
        CornerFact("width change", "turn 13", "widened for 2022", _MELBOURNE, 3.5),
        _runoff("turn 6", "gravel up to the back of the kerb (2025)",
                Source("https://f1i.com/news/529981-fia-confirms-albert-park-safety-changes-ahead-of-2025-aussie-gp.html/amp"))),
        note="the fastest pit times of 2025 (13 s, all on lap 2) are not normal stops, so none is given"),
    "Catalunya": CircuitFacts(72, "nearby", 70, Source(_WIKI + "Montmel%C3%B3"), 21.739, "1262/spain", corners=(
        _runoff("turn 1", "run-off widened with 70 more metres of gravel (2023)",
                Source(_F1 + "circuit-de-barcelona-catalunya-to-feature-new-configuration-for-2023-spanish.6ZQgemg7eOlAJbBtu56PHE")),),
        note="altitude of the town of Montmelo; the circuit probably lies higher"),
    "Budapest": CircuitFacts(233, "circuit", 20, Source("https://www.helis.com/database/gps/hbp01_hu", read=False),
                             20.940, "1266/hungary", corners=(
        _runoff("turn 5", "four metres of the grass strip replaced by gravel (2024)",
                Source("https://www.motorsportweek.com/2024/07/21/fia-adds-gravel-in-hungary-turn-5-after-tsunodas-big-f1-shunt/")),),
        note="altitude of the circuit's heliport, 765 ft"),
    "Spielberg": CircuitFacts(660, "nearby", 50, Source(_WIKI + "Spielberg,_Styria"), 21.210, "1264/austria", corners=(
        _runoff("turn 6", "gravel beyond a paved strip (2024)", _TRACK_LIMITS),
        _runoff("turns 9 and 10", "gravel strips behind a 1 m kerb, then a large asphalt run-off (2024)", _AUSTRIA)),
        note="altitude of the town; a search summary gave 677 m for the circuit, but the page did not show it"),
    "Sakhir": CircuitFacts(23, "nearby", 20,
                           Source("https://aim.mtt.gov.bh/eAIP/2025-09-04-AIRAC/html/eAIP/OB-AD-2.OBKH-en-BH.html"), 24.035, "1257/bahrain",
                           note="altitude of Sakhir air base, 76 ft; formula1.com puts most of the circuit below sea level"),
    "YasMarina": CircuitFacts(5, "estimate", 5, None, 21.323, "1276/abu-dhabi", corners=(
        CornerFact("banking", "turn 9", "five degrees of banking",
                   Source("https://www.the-race.com/formula-1/inside-abu-dhabis-tougher-track-with-new-signature-corner"), 5.0),
        CornerFact("width", "turn 5", "a 20-metre-wide hairpin",
                   Source("https://speedcafe.com/yas-marina-shows-off-circuit-modifications/"), 20.0)),
        note="altitude: a man-made island at the sea"),
    "Montreal": CircuitFacts(14, "estimate", 8, None, 23.223, "1263/canada",
                             note="from a search summary, 46 ft as the mean of Notre Dame Island; its page was not found. "
                                  "The city's lowest point is 6 m (en.wikipedia.org/wiki/Montreal)"),
    "Austin": CircuitFacts(150, "circuit", 20, Source("https://www.komoot.com/highlight/6569267"), 23.452, "1271/united-states", corners=(
        _runoff("turns 6, 13, 14 and 15", "outer 1.5 m of the asphalt verge replaced by turf (2024)", _COTA),
        _runoff("turn 11", "resin-bound gravel (2024)", _COTA))),
    "Monaco": CircuitFacts(6, "nearby", 25, Source(_WIKI + "Monaco_Heliport"), 23.565, "1261/monaco", 19.4,
                           Source(_F1 + "need-to-know-the-most-important-facts-stats-and-trivia-ahead-of-the-2025-monaco-grand-prix.7FbX7r8dNJZQF6jnyLnoJC"),
                           note="altitude of the heliport; the road climbs about 42 m above the harbour. formula1.com's "
                                "'Highs and lows' says 47.5 m for the lowest point: not used, since that is beside the sea"),
    "Singapore": CircuitFacts(9, "nearby", 9, Source("https://en-us.topographic-map.com/map-cbh33q/Marina-Bay/"), 23.314, "1270/singapore",
                              note="mean of Marina Bay, 30 ft; geonames.org/8394304 says 0 m (SRTM3) and 28 m (ASTER)"),
    "Jeddah": CircuitFacts(12, "nearby", 10, Source(_WIKI + "Jeddah"), 20.131, "1258/saudi-arabia", corners=(
        CornerFact("banking", "turn 13", "slightly banked (12 degrees)",
                   Source("https://www.mclaren.com/racing/formula-1/2021/saudi-arabian-grand-prix/jeddah-track-guide/"), 12.0),)),
    "Baku": CircuitFacts(-24, "circuit", 10,
                         Source(_F1 + "highs-and-lows-which-f1-track-has-the-most-elevation-changes-.7I9JEcBw3R2AqXbnJ6hyvc"),
                         19.809, "1269/azerbaijan", corners=(
        CornerFact("width", "turns 8 and 9", "narrowest point of the circuit",
                   Source(_F1 + "circuit-guide-everything-you-need-to-know-about-the-baku-city-circuit.320UGBNQu2ALdgAtax1gRn"), 7.6),),
        note="altitude of the lowest point; another source says -28 m"),
    **{name: CircuitFacts(altitude, "circuit", 65, _OUTLINES) for name, altitude in (
        ("Shanghai", 14), ("MexicoCity", 2232), ("SaoPaulo", 765), ("Imola", 47), ("Lusail", 5), ("Miami", 1),
        ("LasVegas", 610), ("Zandvoort", 3))},
}


__all__ = ["FACTS", "CircuitFacts", "CornerFact", "Source"]
