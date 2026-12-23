"""Air, wind, rain and the state of the track surface (dynamic car only).

BatchSim(..., effects=[Sky(Weather(rain=2))]). All cars on the same circuit share its surface: each one lays
rubber where it drives, throws marbles beside its line and pushes water off it.

[R] published, [P] physics, [E] estimate.
  Crossovers [R]: intermediates pay off once laps take about 110-112% of a dry lap (pirelli.com, "When it's
  time to change from slick to wet tyres"), full wets at about 118% (Pirelli's motorsport manager, quoted by
  motorsport.com). The grip numbers below are estimates and still have to be checked against those two.

The wind is the one at the height of the car; weather stations, higher up, read more. Its sideways push is in
sim/airflow.py, which only the corrected car has. Left out: spray, and shelter from stands and trees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit, prange, vectorize

from f1sim.car.condition_params import INTERMEDIATE, SOFT, WET
from f1sim.car.dynamic import AIR_DENSITY

from . import kernel
from .dynamics import COND
from .effects import Effect

GAS_CONSTANT = 287.05        # J/(kg K), dry air [P]
KELVIN = 273.15
SCALE_HEIGHT_M = 8400.0      # pressure falls by a factor e over this height [P]
GUST_S = 4.0                 # s, how long a gust lasts [E]
LOW_SPEED = 10.0             # m/s; below it the wind counts as if the car did this speed, to keep the ratio finite

CELL_M, LANE_M = 10.0, 0.5   # size of the patches of road whose rubber and water are followed
HALF_LANES = 24              # lanes either side of the centreline: 12 m
TYRE_HALF_M = 0.8            # tyres run this far either side of the car's middle

GREEN_GRIP = 0.96            # grip of a clean track as a share of a rubbered-in one [E]
RUBBER_PASS = 0.02           # share of the missing rubber that one car lays in one pass [E]
WASH_PER_MM = 0.15           # share of the rubber and marbles that 1 mm of rain takes away [E]
RUBBER_WET_LOSS = 0.06       # extra grip lost on a wet, fully rubbered line: why drivers leave it in the rain [E]
MARBLE_LOSS = 0.12           # grip lost where marbles lie thick [E]
MARBLE_PASS = 0.004          # share of the bare road beside its tyres that one car covers with marbles [E]
MARBLE_LANES = (3, 8)        # how many lanes outside the tyres they land: 1.5 to 4 m [E]
SWEPT = 0.5                  # share of the marbles that a car driving over them throws aside [E]
SURFACE_S = 1.0              # s between updates of the whole surface, which would be slow in every step

GRIP_FRONT, GRIP_REAR, DRAG = COND["grip_front"], COND["grip_rear"], COND["drag"]
LIFT_FRONT, LIFT_REAR = COND["lift_front"], COND["lift_rear"]

DRAIN_S = 900.0              # s, time constant at which water runs off [E]
DRY_MM_S = 2.0e-4            # mm/s that evaporates from a 40 C track in still air [E]
PUSH_PASS = 0.04             # share of the water that one car clears from its lanes [E]
DAMP_MM = 0.05               # depth at which half of the loss on a damp road has come [E]

# Per tyre: slick, intermediate, wet [E]. Fitted so that intermediates overtake slicks at 110-112% of the dry lap time
# and wets overtake intermediates near 118% (Pirelli's figures), on Spielberg and Silverstone (test_wet_crossovers.py).
WET_LOSS = np.array([0.45, 0.24, 0.25])     # grip lost on a thoroughly wet road
WETTED_MM = np.array([0.05, 0.01, 0.01])    # water at which half of that is lost: a thin film is enough for treaded rubber
CLEARS_MM = np.array([0.15, 1.2, 3.0])      # water that the tread still clears at FLOAT_SPEED
FLOAT_SPEED = 70.0                          # m/s
FLOAT_LOSS = 0.8                            # further share lost when the tyre floats on the water


@dataclass(frozen=True)
class Weather:
    air_temp: float = 25.0       # C
    road_temp: float = 40.0      # C
    pressure: float | None = None  # hPa at the track; None works it out from the altitude
    altitude: float = 0.0        # m
    wind: float = 0.0            # m/s, mean
    wind_towards: float = 0.0    # rad, direction it blows TO, in the circuit's x-y axes
    gusts: float = 0.0           # m/s, typical size of the changes
    rain: float = 0.0            # mm/h
    cloud: float = 0.0           # 0 clear, 1 overcast: for the picture only, its effect on the road is in road_temp
    water: float = 0.0           # mm on the road at the start
    marbles: float = 0.0         # 0 none, 1 thick, everywhere
    rubber: float = 1.0          # 0 clean, 1 as rubbered-in as in qualifying, where the car's grip was fitted

    def __post_init__(self):
        limits = {"air_temp": (-20, 55), "road_temp": (-20, 75), "altitude": (-500, 4000), "wind": (0, 40),
                  "gusts": (0, 20), "rain": (0, 200), "water": (0, 20), "rubber": (0, 1), "marbles": (0, 1), "cloud": (0, 1)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between {low} and {high}, got {getattr(self, name)}")
        if self.pressure is not None and not 500 <= self.pressure <= 1100:
            raise ValueError(f"pressure must be between 500 and 1100 hPa, got {self.pressure}")

    @property
    def density(self) -> float:
        """kg/m^3"""
        pressure = 1013.25 * math.exp(-self.altitude / SCALE_HEIGHT_M) if self.pressure is None else self.pressure
        return 100 * pressure / (GAS_CONSTANT * (self.air_temp + KELVIN))

    @property
    def cooling(self) -> float:
        """How well this air carries heat away at a given speed, 1 in air of AIR_DENSITY: turbulent flow takes heat with the 0.8th power
        of the mass that passes [P]. 0.80 in Mexico City."""
        return (self.density / AIR_DENSITY) ** 0.8


@njit(cache=True)
def grip_in_water(depth, speed, tread):
    depth = max(depth, 0.0)
    film = 1 - WET_LOSS[tread] * depth / (depth + WETTED_MM[tread])
    s = max(abs(speed), 1.0)
    over = max(depth * s * s / (CLEARS_MM[tread] * FLOAT_SPEED * FLOAT_SPEED) - 1, 0.0)
    return film * (1 - FLOAT_LOSS * over / (1 + over))


@vectorize(["float64(float64, float64, int64)"], cache=True)
def wet_grip(depth, speed, tread):
    """Share of the dry grip left with `depth` mm of water. `tread`: 0 slick, 1 intermediate, 2 wet."""
    return grip_in_water(depth, speed, tread)


def tread_of(compound) -> np.ndarray:
    """0 slick, 1 intermediate, 2 wet, from the compound numbers of the condition model."""
    compound = np.asarray(compound)
    return np.where(compound == INTERMEDIATE, 1, np.where(compound == WET, 2, 0))


@njit(cache=True)
def _lane(lane):
    return min(max(lane, 0), 2 * HALF_LANES - 1)


@njit(cache=True)
def _feel_patch(c, cond, grip, depth, wetness, cell, lanes, bare, water, marbles, cells, length, track_id, s, lateral,
                v, vy, compound):
    k = track_id[c]
    i = cell[c] = min(max(int(s[c] / length[k] * cells[k]), 0), cells[k] - 1)
    right = lanes[c, 0] = _lane(int(np.floor((lateral[c] - TYRE_HALF_M) / LANE_M)) + HALF_LANES)
    left = lanes[c, 1] = _lane(int(np.floor((lateral[c] + TYRE_HALF_M) / LANE_M)) + HALF_LANES)
    depth[c] = (water[k, i, right] + water[k, i, left]) / 2
    laid = 1 - (bare[k, i, right] + bare[k, i, left]) / 2
    loose = (marbles[k, i, right] + marbles[k, i, left]) / 2
    wet = wetness[c] = depth[c] / (depth[c] + DAMP_MM)
    rubbered = GREEN_GRIP + (1 - GREEN_GRIP) * laid
    tread = 1 if compound[c] == INTERMEDIATE else 2 if compound[c] == WET else 0
    grip[c] = (rubbered * (1 - RUBBER_WET_LOSS * laid * wet) * (1 - MARBLE_LOSS * loose * (1 - wet))
               * grip_in_water(depth[c], np.hypot(v[c], vy[c]), tread))
    cond[c, GRIP_FRONT] *= grip[c]
    cond[c, GRIP_REAR] *= grip[c]


@njit(cache=True)
def _feel_wind(c, cond, headwind, crosswind, heading, v, east, north, thickness):
    along, across = np.cos(heading[c]), np.sin(heading[c])
    headwind[c] = -(along * east + across * north)
    crosswind[c] = along * north - across * east
    speed = max(abs(v[c]), LOW_SPEED)
    press = thickness * (max(speed + headwind[c], 0.0) / speed) ** 2
    cond[c, DRAG] *= press
    cond[c, LIFT_FRONT] *= press
    cond[c, LIFT_REAR] *= press


@njit(cache=True, parallel=True)
def feel_sky(cond, grip, depth, wetness, cell, lanes, bare, water, marbles, cells, length, track_id, s, lateral,
             v, vy, compound, headwind, crosswind, heading, east, north, thickness, many):
    """Fills `cell` and `lanes` (the patch along the road and the two lanes, right and left, under each car's tyres),
    `depth`, `wetness`, `grip` and the winds, and works grip and air into `cond`."""
    if many:
        for c in prange(len(cond)):
            _feel_patch(c, cond, grip, depth, wetness, cell, lanes, bare, water, marbles, cells, length, track_id, s,
                        lateral, v, vy, compound)
            _feel_wind(c, cond, headwind, crosswind, heading, v, east, north, thickness)
    else:
        for c in range(len(cond)):
            _feel_patch(c, cond, grip, depth, wetness, cell, lanes, bare, water, marbles, cells, length, track_id, s,
                        lateral, v, vy, compound)
            _feel_wind(c, cond, headwind, crosswind, heading, v, east, north, thickness)


@njit(cache=True)
def rain_on(water, stays, fallen, dried):
    level = water.ravel()  # a view: the arrays are contiguous
    for i in range(len(level)):
        level[i] = max(level[i] * stays + fallen - dried, 0.0)


@njit(cache=True)
def wash(bare, marbles, stays):
    missing, loose = bare.ravel(), marbles.ravel()
    for i in range(len(missing)):
        missing[i] = 1 - (1 - missing[i]) * stays
        loose[i] *= stays


@njit(cache=True)
def drive_over(bare, water, marbles, last, track_id, cell, lanes, v, off, free_drive):
    """What each car that enters a new patch does to it. Cars may share a patch, so every stage is done for all of them
    before the next one, and each judges the road as the stage before left it."""
    fresh = np.array([c for c in range(len(last)) if cell[c] != last[c] and abs(v[c]) > 1.0 and (free_drive or not off[c])],
                     dtype=np.int64)
    last[:] = cell
    dry = np.empty((len(fresh), 2), dtype=np.bool_)  # no rubber sticks to a wet road, and none breaks off
    for j, c in enumerate(fresh):
        for side in range(2):
            dry[j, side] = water[track_id[c], cell[c], lanes[c, side]] < DAMP_MM
    for j, c in enumerate(fresh):
        for side in range(2):
            at = track_id[c], cell[c], lanes[c, side]
            bare[at] *= 1 - RUBBER_PASS * dry[j, side]
            water[at] *= 1 - PUSH_PASS
            marbles[at] *= 1 - SWEPT
    first, end = MARBLE_LANES
    thrown = np.zeros((len(fresh), 2, end - first))
    for j, c in enumerate(fresh):
        if dry[j, 0] or dry[j, 1]:
            for side, away in enumerate((-1, 1)):
                for m in range(end - first):
                    lane = lanes[c, side] + away * (first + m)
                    if 0 <= lane < 2 * HALF_LANES:
                        thrown[j, side, m] = MARBLE_PASS * (1 - marbles[track_id[c], cell[c], lane])
    for j, c in enumerate(fresh):
        for side, away in enumerate((-1, 1)):
            for m in range(end - first):
                if thrown[j, side, m] > 0:
                    at = track_id[c], cell[c], lanes[c, side] + away * (first + m)
                    marbles[at] = min(marbles[at] + thrown[j, side, m], 1.0)


class Sky(Effect):
    """The weather now, and the rubber, marbles and water on each circuit of a BatchSim.

    `tread` is what cars run when the simulation has no tyre model (wearing=False): 0 slick, 1 intermediate, 2 wet.
    """

    def __init__(self, weather: Weather = Weather(), seed: int = 0, tread: int = 0):
        if tread not in (0, 1, 2):
            raise ValueError("tread must be 0 (slick), 1 (intermediate) or 2 (wet)")
        self.weather, self._rng, self._tread = weather, np.random.default_rng(seed), tread
        self._gust, self._since = np.zeros(2), 0.0

    def bind(self, sim) -> None:
        n, w = sim.n_cars, self.weather
        self._length = np.array([t.length for t in sim.tracks])
        self._cells = np.maximum((self._length // CELL_M).astype(int), 1)
        shape = (len(self._length), self._cells.max(), 2 * HALF_LANES)
        self.bare = np.full(shape, 1.0 - w.rubber)   # rubber still missing, 0..1
        self.marbles, self.water = np.full(shape, w.marbles), np.full(shape, w.water)
        self.grip, self.depth, self.headwind = np.ones(n), np.full(n, float(w.water)), np.zeros(n)
        self.crosswind, self.wind = np.zeros(n), np.zeros(n)
        self._cell, self._lanes = np.zeros(n, dtype=np.int64), np.zeros((n, 2), dtype=np.int64)  # patch under each car
        self._last = np.full(n, -1, dtype=np.int64)  # patch each car was in, so that a slow car counts once
        self._condition = sim.condition
        self._compound = np.full(n, (SOFT, INTERMEDIATE, WET)[self._tread]) if sim.condition is None else None
        self._wetness = np.zeros(n)                  # used without tyre model only
        self._warm_up_air()

    def change(self, **values) -> None:
        """New conditions from now on, such as change(rain=5). The surface keeps its rubber and water."""
        self.weather = replace(self.weather, **values)
        self._warm_up_air()

    def resurface(self, rubber: float = 1.0, marbles: float = 0.0, water: float = 0.0) -> None:
        """The same road everywhere again, as at the start of a day."""
        self.bare[:], self.marbles[:], self.water[:] = 1.0 - rubber, marbles, water
        self._since = 0.0

    def renew(self, sim, c: int) -> None:
        self._last[c] = -1

    def before(self, sim, cond, actions) -> None:
        self._blow(sim.dt)
        self._since += sim.dt
        if self._since >= SURFACE_S - 1e-9:
            self._change_surface(self._since)
            self._since = 0.0
        condition, w = sim.condition, self.weather
        east = w.wind * math.cos(w.wind_towards) + self._gust[0]
        north = w.wind * math.sin(w.wind_towards) + self._gust[1]
        self.wind[:] = np.hypot(east, north)
        feel_sky(cond, self.grip, self.depth, self._wetness if condition is None else sim.wearing.wetness, self._cell,
                 self._lanes, self.bare, self.water, self.marbles, self._cells, self._length, sim.track_id, sim.s, sim.lateral,
                 sim.v, sim.vy, self._compound if condition is None else condition.state.compound, self.headwind,
                 self.crosswind, sim.heading, east, north, w.density / AIR_DENSITY, sim.n_cars >= kernel.PARALLEL_FROM)
        drive_over(self.bare, self.water, self.marbles, self._last, sim.track_id, self._cell, self._lanes, sim.v, sim.off,
                   sim.free_drive)

    @property
    def patches(self) -> np.ndarray:
        """How many patches of CELL_M `water`, `bare` and `marbles` have along each circuit."""
        return self._cells

    def grip_at_speed(self, sim, least: float) -> np.ndarray:
        """Grip of the road under each car, judged for at least this speed: water that is harmless in a slow corner
        floats the tyres at the end of the next straight."""
        tread = self._tread if sim.condition is None else tread_of(sim.condition.state.compound)
        v = np.hypot(sim.v, sim.vy)
        return self.grip * wet_grip(self.depth, np.maximum(v, least), tread) / wet_grip(self.depth, v, tread)

    def ahead(self, water, seconds, passes_per_s: float = 0.0) -> np.ndarray:
        """mm of water to expect `seconds` from now where there are `water` mm, if the rain stays as it is.

        Solves the same balance as `_change_surface`, plus the water that cars push away: `passes_per_s` of them drive
        over each place.
        """
        w = self.weather
        rate = 1 / DRAIN_S - np.log(1 - PUSH_PASS) * passes_per_s
        level = (w.rain / 3600 - self._drying()) / rate
        return np.maximum(level + (np.asarray(water, dtype=float) - level) * np.exp(-rate * np.asarray(seconds)), 0.0)

    def _drying(self) -> float:
        """mm/s that evaporate."""
        return DRY_MM_S * max(self.weather.road_temp / 40.0, 0.1) * (1 + self.weather.wind / 5.0)

    def channels(self) -> tuple:
        from .telemetry import Channel  # it imports the dynamics module too; late, to keep this one light
        return (Channel("track_water", "weather", "mm", "water under the tyres", lambda p: self.depth),
                Channel("surface_grip", "weather", "%", "grip of rubber, marbles and water", lambda p: 100 * self.grip),
                Channel("headwind", "weather", "km/h", "+ from ahead", lambda p: 3.6 * self.headwind),
                Channel("crosswind", "weather", "km/h", "+ blowing to the left",
                        lambda p: 3.6 * self.crosswind),
                Channel("wind_speed", "weather", "km/h", "with gusts", lambda p: 3.6 * self.wind),
                *(Channel(name, "weather", unit, about,
                          lambda p, name=name: np.full(p.sim.n_cars, getattr(self.weather, name)))
                  for name, unit, about in (("air_temp", "C", "air temperature"), ("road_temp", "C", "road temperature"),
                                            ("rain", "mm/h", "rain falling now"))),
                Channel("cloud", "weather", "%", "sky covered by clouds", lambda p: np.full(p.sim.n_cars, 100 * self.weather.cloud)))

    def _warm_up_air(self) -> None:
        """Tyres and brakes cool in this air and on this road, if they are simulated."""
        if self._condition is None:
            return
        before = list(self._condition.car_params)  # cars that shared one object still do: a thousand copies are slow to read
        warmed = {id(p): replace(p, air_temp=self.weather.air_temp, road_temp=self.weather.road_temp) for p in before}
        for c, params in enumerate(before):
            self._condition.set_params(c, warmed[id(params)])

    def _blow(self, dt: float) -> None:
        """Gusts wander around the mean wind: each one fades over GUST_S while new ones come."""
        if not self.weather.gusts:
            self._gust = np.zeros(2)
            return
        keep = np.exp(-dt / GUST_S)
        self._gust = keep * self._gust + self.weather.gusts * np.sqrt(1 - keep**2) * self._rng.standard_normal(2)

    def _change_surface(self, dt: float) -> None:
        """Rain falls, water runs off and evaporates, rubber washes away."""
        w = self.weather
        fallen = w.rain * dt / 3600
        if not fallen and not self.water.max() > 0:
            return
        rain_on(self.water, np.exp(-dt / DRAIN_S), fallen, self._drying() * dt)
        if fallen:
            wash(self.bare, self.marbles, np.exp(-WASH_PER_MM * fallen))


def sky_of(sim) -> Sky:
    """The Sky of a simulation, for effects that need to know its air."""
    sky = next((e for e in sim.effects if isinstance(e, Sky)), None)
    if sky is None:
        raise ValueError("thin_air needs a Sky among the effects")
    return sky
