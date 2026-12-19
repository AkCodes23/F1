"""Air, wind, rain and the state of the track surface (dynamic car only).

BatchSim(..., effects=[Sky(Weather(rain=2))]). All cars on the same circuit share its surface: each one lays
rubber where it drives, throws marbles beside its line and pushes water off it.

[R] published, [P] physics, [E] estimate.
  Crossovers [R]: intermediates pay off once laps take about 110-112% of a dry lap (pirelli.com, "When it's
  time to change from slick to wet tyres"), full wets at about 118% (Pirelli's motorsport manager, quoted by
  motorsport.com). The grip numbers below are estimates and still have to be checked against those two.

Left out: the sideways push of the wind, and spray.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from f1sim.car.condition_params import INTERMEDIATE, WET
from f1sim.car.dynamic import AIR_DENSITY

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
MARBLE_LANES = np.arange(3, 8)  # how many lanes outside the tyres they land: 1.5 to 4 m [E]
SWEPT = 0.5                  # share of the marbles that a car driving over them throws aside [E]
SURFACE_S = 1.0              # s between updates of the whole surface, which would be slow in every step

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
    water: float = 0.0           # mm on the road at the start
    marbles: float = 0.0         # 0 none, 1 thick, everywhere
    rubber: float = 1.0          # 0 clean, 1 as rubbered-in as in qualifying, where the car's grip was fitted

    def __post_init__(self):
        limits = {"air_temp": (-20, 55), "road_temp": (-20, 75), "altitude": (-500, 4000), "wind": (0, 40),
                  "gusts": (0, 20), "rain": (0, 200), "water": (0, 20), "rubber": (0, 1), "marbles": (0, 1)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between {low} and {high}, got {getattr(self, name)}")
        if self.pressure is not None and not 500 <= self.pressure <= 1100:
            raise ValueError(f"pressure must be between 500 and 1100 hPa, got {self.pressure}")

    @property
    def density(self) -> float:
        """kg/m^3"""
        pressure = 1013.25 * np.exp(-self.altitude / SCALE_HEIGHT_M) if self.pressure is None else self.pressure
        return 100 * pressure / (GAS_CONSTANT * (self.air_temp + KELVIN))


def wet_grip(depth, speed, tread) -> np.ndarray:
    """Share of the dry grip left with `depth` mm of water. `tread`: 0 slick, 1 intermediate, 2 wet."""
    depth, speed, tread = np.maximum(depth, 0.0), np.abs(speed), np.asarray(tread)
    film = 1 - WET_LOSS[tread] * depth / (depth + WETTED_MM[tread])
    clears = CLEARS_MM[tread] * (FLOAT_SPEED / np.maximum(speed, 1.0)) ** 2
    over = np.maximum(depth / clears - 1, 0.0)
    return film * (1 - FLOAT_LOSS * over / (1 + over))


def tread_of(compound) -> np.ndarray:
    """0 slick, 1 intermediate, 2 wet, from the compound numbers of the condition model."""
    compound = np.asarray(compound)
    return np.where(compound == INTERMEDIATE, 1, np.where(compound == WET, 2, 0))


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
        self.grip, self.depth, self.headwind = np.ones(n), np.zeros(n), np.zeros(n)
        self.crosswind, self.wind = np.zeros(n), np.zeros(n)  # for the telemetry only
        self._last = np.full(n, -1)                  # patch each car was in, so that a slow car counts once
        self._condition = sim.condition
        self._warm_up_air()

    def change(self, **values) -> None:
        """New conditions from now on, such as change(rain=5). The surface keeps its rubber and water."""
        self.weather = replace(self.weather, **values)
        self._warm_up_air()

    def renew(self, sim, c: int) -> None:
        self._last[c] = -1

    def before(self, sim, cond, actions) -> None:
        self._blow(sim.dt)
        self._since += sim.dt
        if self._since >= SURFACE_S - 1e-9:
            self._change_surface(self._since)
            self._since = 0.0
        cell, lanes = self._under(sim.track_id, sim.s, sim.lateral)
        self._feel_surface((sim.track_id[:, None], cell[:, None], lanes), np.hypot(sim.v, sim.vy), sim.condition, cond)
        if sim.wearing:
            sim.wearing.wetness[:] = self.depth / (self.depth + DAMP_MM)
        self._feel_air(sim.heading, sim.v, cond)
        self._drive_over(sim.track_id, cell, lanes, (np.abs(sim.v) > 1.0) & (sim.free_drive | ~sim.off))

    def grip_at_speed(self, sim, least: float) -> np.ndarray:
        """Grip of the road under each car, judged for at least this speed: water that is harmless in a slow corner
        floats the tyres at the end of the next straight."""
        tread = self._tread if sim.condition is None else tread_of(sim.condition.state.compound)
        v = np.hypot(sim.v, sim.vy)
        return self.grip * wet_grip(self.depth, np.maximum(v, least), tread) / wet_grip(self.depth, v, tread)

    def channels(self) -> tuple:
        from .telemetry import Channel  # it imports the dynamics module too; late, to keep this one light
        return (Channel("track_water", "weather", "mm", "water under the tyres", lambda p: self.depth),
                Channel("surface_grip", "weather", "%", "grip of rubber, marbles and water", lambda p: 100 * self.grip),
                Channel("headwind", "weather", "km/h", "+ from ahead", lambda p: 3.6 * self.headwind),
                Channel("crosswind", "weather", "km/h", "+ blowing to the left; the car does not feel it",
                        lambda p: 3.6 * self.crosswind),
                Channel("wind_speed", "weather", "km/h", "with gusts", lambda p: 3.6 * self.wind),
                *(Channel(name, "weather", unit, about,
                          lambda p, name=name: np.full(p.sim.n_cars, getattr(self.weather, name)))
                  for name, unit, about in (("air_temp", "C", "air temperature"), ("road_temp", "C", "road temperature"),
                                            ("rain", "mm/h", "rain falling now"))))

    def _warm_up_air(self) -> None:
        """Tyres and brakes cool in this air and on this road, if they are simulated."""
        if self._condition is None:
            return
        for c, params in enumerate(self._condition.car_params):
            self._condition.set_params(c, replace(params, air_temp=self.weather.air_temp, road_temp=self.weather.road_temp))

    def _feel_surface(self, at, speed, condition, cond) -> None:
        tread = self._tread if condition is None else tread_of(condition.state.compound)
        self.depth = self.water[at].mean(axis=1)
        laid, marbles = 1 - self.bare[at].mean(axis=1), self.marbles[at].mean(axis=1)
        wet = self.depth / (self.depth + DAMP_MM)
        rubbered = GREEN_GRIP + (1 - GREEN_GRIP) * laid
        self.grip = (rubbered * (1 - RUBBER_WET_LOSS * laid * wet) * (1 - MARBLE_LOSS * marbles * (1 - wet))
                     * wet_grip(self.depth, speed, tread))
        cond[:, COND["grip_front"]] *= self.grip
        cond[:, COND["grip_rear"]] *= self.grip

    def _feel_air(self, heading, v, cond) -> None:
        w = self.weather
        east = w.wind * np.cos(w.wind_towards) + self._gust[0]
        north = w.wind * np.sin(w.wind_towards) + self._gust[1]
        self.headwind = -(np.cos(heading) * east + np.sin(heading) * north)
        self.crosswind = np.cos(heading) * north - np.sin(heading) * east
        self.wind = np.full(len(v), np.hypot(east, north))
        speed = np.maximum(np.abs(v), LOW_SPEED)
        press = w.density / AIR_DENSITY * (np.maximum(speed + self.headwind, 0.0) / speed) ** 2
        for name in ("drag", "lift_front", "lift_rear"):
            cond[:, COND[name]] *= press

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
        if not fallen and not self.water.any():
            return
        warm = max(w.road_temp / 40.0, 0.1) * (1 + w.wind / 5.0)
        self.water = np.maximum(self.water * np.exp(-dt / DRAIN_S) + fallen - DRY_MM_S * warm * dt, 0.0)
        if fallen:
            stays = np.exp(-WASH_PER_MM * fallen)
            self.bare = 1 - (1 - self.bare) * stays
            self.marbles = self.marbles * stays

    def _under(self, track_id, s, lateral) -> tuple[np.ndarray, np.ndarray]:
        """The patch along the road and the two lanes, right and left, that each car's tyres are on."""
        cells = self._cells[track_id]
        cell = np.clip((s / self._length[track_id] * cells).astype(int), 0, cells - 1)
        sides = np.asarray(lateral)[:, None] + np.array([-TYRE_HALF_M, TYRE_HALF_M])
        return cell, _lane(np.floor(sides / LANE_M).astype(int) + HALF_LANES)

    def _drive_over(self, track_id, cell, lanes, moving) -> None:
        """What each car that enters a new patch does to it. `.at` counts every car when several share a patch."""
        new = np.flatnonzero(moving & (cell != self._last))
        self._last = cell
        if not len(new):
            return
        k, i = track_id[new][:, None], cell[new][:, None]
        tyres = (k, i, lanes[new])
        dry = self.water[tyres] < DAMP_MM  # no rubber sticks to a wet road, and none breaks off
        np.multiply.at(self.bare, tyres, 1 - RUBBER_PASS * dry)
        np.multiply.at(self.water, tyres, 1 - PUSH_PASS)
        np.multiply.at(self.marbles, tyres, 1 - SWEPT)
        beside = np.concatenate([lanes[new][:, :1] - MARBLE_LANES, lanes[new][:, 1:] + MARBLE_LANES], axis=1)
        inside = (beside >= 0) & (beside < 2 * HALF_LANES)
        at = (k, i, _lane(beside))
        np.add.at(self.marbles, at, MARBLE_PASS * inside * dry.any(axis=1)[:, None] * (1 - self.marbles[at]))
        self.marbles[at] = np.minimum(self.marbles[at], 1.0)


def _lane(lane: np.ndarray) -> np.ndarray:
    return np.clip(lane, 0, 2 * HALF_LANES - 1)
