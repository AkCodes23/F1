"""Engine modes, ERS modes, brake bias and brake-by-wire (dynamic car only), 2022-2025 rules.

    pu = PowerUnit()
    sim = BatchSim(["Monza"], 4, "f1-2025", wearing=True, effects=[pu])
    pu.set_mode(0, engine="save", ers="balanced"); pu.set_bias(1, front=0.60, migration=0.03)

With wearing=True the battery, fuel and per-lap limits are those of the condition model: an engine mode changes the
car's ConditionParams, an ERS mode cuts the share of the motor that Wearing asked for, and the condition model books
the result. Without it, a car in any ERS mode but "auto" gets a small battery of its own here, with the same numbers.

ERS modes
  auto      what the car does without this module: Wearing's throttle rule, or DynamicCar's lap-average power
  harvest   only recover
  balanced  deploy where a joule saves most time, and per lap only about what a lap gives back
  deploy    deploy whenever the throttle asks, to defend or overtake; the battery empties within about a lap
  off       neither (a failed motor)
  race      like balanced, but each car spends what its own last lap gave back and steers its charge to a set level; the
            battery fades out along a straight and the MGU-H, where it may, feeds the motor to the end of it
Why a plan, and how it is made: sim/energy_plan.py.

Engine modes: a rule brought in at the 2020 Italian GP keeps the combustion engine in one mode from qualifying to the
end of the race, slow laps excepted; ERS settings and the overtake button stay free [1][2] (2022-25 text not checked).
Nothing here enforces that; `mode(c)` tells the rules what is set.

[R] published, [P] physics, [E] estimate.
  [1] the-race.com "Everything you need to know about F1's 'party mode' ban"
  [2] autosport.com "What's an F1 engine party mode? Why is it banned?"
  [3] mercedesamgf1.com "Formula One brake systems, explained": balance as a function of brake pressure, moving to the
      rear as the pedal is released; if brake-by-wire fails the pedal acts directly on the rear calipers
  [4] formula1.com "Technical analysis - brake-by-wire systems explained": rear pressure is lowered by what the MGU-K does
  [5] f1-fansite.com "Brake balance": usually 55-60% front
Fuel flow, MGU-K power and energy limits come from car/condition_params.py, with their sources.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from f1sim.car.condition_params import ConditionParams

from .dynamics import COND, FORCE
from .effects import Effect
from .energy_plan import Budget, deployment_plan, fading_share, lap_plan  # noqa: F401  (the second one is used from here elsewhere)
from .telemetry import Channel
from .wearing import DEPLOY_FROM, DRIVELINE, matched_engine

ENGINE_MODES = ("save", "standard", "push")
ERS_MODES = ("auto", "harvest", "balanced", "deploy", "off", "race")
FAULTS = ("none", "stuck", "lost", "bypass")
STANDARD = ENGINE_MODES.index("standard")
AUTO, BALANCED, RACE = (ERS_MODES.index(name) for name in ("auto", "balanced", "race"))
BYPASS = FAULTS.index("bypass")

DEPLOYS = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])    # per ERS mode; "balanced" and "race" also follow a plan
RECOVERS = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
# Per fault: the motor still brakes; the friction brakes still make room for it.
MOTOR_WORKS = np.array([1.0, 1.0, 0.0, 0.0])
FRICTION_YIELDS = np.array([1.0, 0.0, 1.0, 0.0])

BIAS_RANGE = (0.40, 0.80)    # share of braking on the front axle that may be set [E]; usual is 0.55-0.60 [R][5]
MIGRATION_LIMIT = 0.10       # [E]


@dataclass(frozen=True)
class PowerUnitParams:
    save_power: float = 0.94     # engine power in "save", as a share of standard [E]
    save_flow: float = 0.90      # fuel flow in "save"; a leaner mixture burns more efficiently [E]
    push_power: float = 1.02     # [E], guided by the few tenths a lap guessed in [2]. Fuel flow stays at the 100 kg/h limit,
    push_flow: float = 1.0       # so the gain has to come from ignition and boost and costs engine life (not simulated)
    response_s: float = 0.0      # s, lag of the rear friction brakes; 0 is a perfect blend, 0.03-0.05 is believable [E]
    battery: ConditionParams | None = None  # only for cars without wearing=True; None: the standard one with the car's engine

    def __post_init__(self):
        if not 0 < self.save_power <= 1 <= self.push_power <= 1.2:
            raise ValueError("engine power must rise from save over standard (1) to push (at most 1.2)")
        if not 0 < self.save_flow <= self.push_flow <= 1:
            raise ValueError("fuel flow must rise from save to push and stay within the legal limit (1)")
        if not 0 <= self.response_s <= 1:
            raise ValueError("response_s must be between 0 and 1 s")


class PowerUnit(Effect):
    """Settings last until they are changed; placing a car renews its battery and brakes, not its settings."""

    def __init__(self, params: PowerUnitParams = PowerUnitParams()):
        self.params, self._sim = params, None

    def bind(self, sim) -> None:
        n, p = sim.n_cars, self.params
        self._sim, self._plan, self._cost, self._budget = sim, None, None, None
        self.engine = np.full(n, STANDARD)            # index into ENGINE_MODES
        self.ers = np.full(n, AUTO)                   # index into ERS_MODES
        self.fault = np.zeros(n, dtype=np.int64)      # index into FAULTS
        self.bias = np.full(n, sim.car.brake_front)   # front share at full pedal
        self.migration = np.zeros(n)                  # how much of it moves to the rear as the pedal is released
        self.bias_now = self.bias.copy()              # front share the last pedal position asked for
        self._power = np.array([p.save_power, 1.0, p.push_power])
        self._flow = np.array([p.save_flow, 1.0, p.push_flow])
        # Parameters without any mode
        self._base = list(sim.condition.car_params) if sim.wearing else [matched_engine(sim.car) if p.battery is None else p.battery] * n
        self._fitted = list(self._base)               # the ones last given to the condition model
        self._limits = _limits(self._base)
        self.store = _Store(n)                        # used without wearing only
        self._asked, self._possible = np.zeros(n), np.ones(n)  # W: motor, and all of the power unit at the wheels
        self._friction = np.zeros(n)                  # N of the rear friction brakes now
        self._note_changes()

    # ---------------------------------------------------------------- settings

    def set_mode(self, c, engine: str | None = None, ers: str | None = None) -> None:
        """Car(s) c (index, list or slice) switch mode; None leaves a setting alone."""
        cars = self._cars(c)
        engine_code = None if engine is None else _code("engine mode", engine, ENGINE_MODES)
        ers_code = None if ers is None else _code("ERS mode", ers, ERS_MODES)
        if engine_code is not None:
            self.engine[cars] = engine_code
        if ers_code is not None:
            self.ers[cars] = ers_code
        self._refit(cars)

    def set_bias(self, c, front: float | None = None, migration: float | None = None) -> None:
        """`front`: share of braking on the front axle at full pedal. `migration`: how much lower that share is
        with the pedal almost released, which helps the car turn in [3]; negative moves it forward instead."""
        cars = self._cars(c)
        front = None if front is None else _within("front", front, *BIAS_RANGE)
        migration = None if migration is None else _within("migration", migration, -MIGRATION_LIMIT, MIGRATION_LIMIT)
        if front is not None:
            self.bias[cars] = self.bias_now[cars] = front
        if migration is not None:
            self.migration[cars] = migration
        self._note_changes()

    def turn(self, cars: np.ndarray, ers: np.ndarray, front: np.ndarray) -> None:
        """Fast, for many cars in every step: ERS modes (index into ERS_MODES) and brake bias. Only modes that leave the
        motor able to recover energy, which need no new parameters."""
        if not (RECOVERS[ers] * RECOVERS[self.ers[cars]] == 1).all():
            raise ValueError("switching the motor off or on goes through set_mode")
        self.ers[cars], self.bias[cars] = ers, np.clip(front, *BIAS_RANGE)
        self._note_changes()

    def set_fault(self, c, fault: str = "none") -> None:
        """Brake-by-wire failures:
        stuck   the friction brakes ignore the motor, which then brakes the rear axle on top of them [E]
        lost    the motor drops out but the friction brakes still make room for it: too little rear braking [E]
        bypass  the safe fallback: the pedal acts directly on the rear calipers [3]; the motor is switched off [E]
        """
        cars, code = self._cars(c), _code("fault", fault, FAULTS)
        self.fault[cars] = code
        self._refit(cars)

    def mode(self, c: int) -> tuple[str, str]:
        """(engine mode, ERS mode) of car c."""
        return ENGINE_MODES[self.engine[c]], ERS_MODES[self.ers[c]]

    def _cars(self, c) -> np.ndarray:
        if self._sim is None:
            raise RuntimeError("give the PowerUnit to a BatchSim (effects=[...]) before changing its settings")
        return np.atleast_1d(np.arange(self._sim.n_cars)[c])

    def _refit(self, cars) -> None:
        """Pass engine mode and motor failures on to the condition model, so that its fuel and energy books hold.

        Call set_mode again after Condition.set_params, which overwrites this.
        """
        if self._sim.wearing:
            condition = self._sim.condition
            for c in cars:
                self._base[c] = self._without_modes(c, condition.car_params[c])
                self._fitted[c] = self._with_modes(c)
                condition.set_params(int(c), self._fitted[c])
            self._limits = _limits(self._base)
        self._note_changes()

    def _without_modes(self, c: int, now: ConditionParams) -> ConditionParams:
        """The parameters behind those that car c has now, which others may have changed since they were fitted."""
        fitted = self._fitted[c]
        if now is fitted:
            return self._base[c]
        weather = {"air_temp": now.air_temp, "road_temp": now.road_temp}
        if now == replace(fitted, **weather):  # only the weather changed (Sky): the modes are still in there
            return replace(self._base[c], **weather)
        return now

    def _with_modes(self, c: int) -> ConditionParams:
        base, power, flow = self._base[c], self._power[self.engine[c]], self._flow[self.engine[c]]
        motor = RECOVERS[self.ers[c]] * MOTOR_WORKS[self.fault[c]]
        if power == flow == motor == 1:
            return base
        return replace(base, engine_power=float(base.engine_power * power), max_fuel_flow=float(base.max_fuel_flow * flow),
                       mguh_power=float(base.mguh_power * flow),  # the turbine lives on the exhaust of the fuel [P]
                       mguk_power=float(base.mguk_power * motor))

    def _note_changes(self) -> None:
        """Skip all work, and leave every number untouched, while nothing is set."""
        car = self._sim.car
        self._blending = self.params.response_s > 0 or bool(np.any(self.fault))
        self._driving = bool(np.any(self.engine != STANDARD) or np.any(self.ers != AUTO) or np.any(self.fault))
        self._braking = self._blending or bool(np.any(self.bias != car.brake_front) or np.any(self.migration))
        if self._cost is None and np.any((self.ers == BALANCED) | (self.ers == RACE)):
            self._make_plans()

    # ---------------------------------------------------------------- the effect

    def renew(self, sim, c: int) -> None:
        self._friction[c] = 0.0
        self.store.renew(c, self._limits.store_capacity[c])
        if self._budget is not None:
            self._budget.renew(c, self._book(sim).charge[c])

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        if not (self._driving or self._braking):
            return
        pedal = np.clip(actions[:, 1], -1, 1)
        if self._driving:
            (self._drive_worn if sim.wearing else self._drive_alone)(sim, cond, pedal)
        if self._braking:
            self._brake(sim, cond, np.maximum(-pedal, 0))

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        if not self._driving or sim.wearing:  # the condition model keeps the books
            return
        pedal, force, lim = np.clip(actions[:, 1], -1, 1), sim.force, self._limits
        mine = active & (self.ers != AUTO)
        used = np.where(pedal > 0, np.clip(force[:, FORCE["engine_w"]] / self._possible, 0, 1), 0.0)
        self.store.new_lap(mine & (sim.lap_clock < 0))  # the line was crossed within this step
        harvest = np.where(pedal < 0, np.minimum(self._recoverable(sim) * MOTOR_WORKS[self.fault],
                                                 np.maximum(force[:, FORCE["brake_rear_w"]], 0)), 0.0)
        self.store.move(sim.dt, mine, used * self._asked, harvest, used * self._flow[self.engine] * lim.mguh_power, lim)

    def _share(self, sim) -> np.ndarray:
        """Share of the motor each car may deploy at its place on the lap."""
        share = DEPLOYS[self.ers] * MOTOR_WORKS[self.fault]
        if self._plan is None:
            return share
        share = np.where(self.ers == BALANCED, share * self._plan[sim.track_id, sim.near], share)
        book = self._book(sim)
        self._budget.update(sim.laps, book.deployed, book.charge)
        lim = self._limits
        direct = np.minimum(lim.mguh_direct * lim.mguh_power * lim.mguk_efficiency / lim.mguk_power, 1.0)
        return np.where(self.ers == RACE, share * fading_share(self._cost[sim.track_id, sim.near], self._budget.joules, direct), share)

    def _book(self, sim):
        return sim.condition.state if sim.wearing else self.store

    def _drive_worn(self, sim, cond, pedal) -> None:
        """Take back the part of the deployment Wearing.apply asked for that the mode does not allow.

        Engine modes are already in: Wearing reads the engine power from the parameters `_refit` changed.
        """
        sim.wearing.limit_deployment(cond, self._share(sim))

    def _drive_alone(self, sim, cond, pedal) -> None:
        """Without a condition model. DynamicCar.power already contains a lap's average of the motor, so a car that
        leaves "auto" swaps it for the engine alone plus what its own battery gives now."""
        lim, power = self._limits, self._power[self.engine]
        throttle = np.clip((pedal - DEPLOY_FROM) / (1 - DEPLOY_FROM), 0, 1)
        room = np.minimum(self.store.charge, lim.deploy_limit - self.store.deployed)
        turbine = lim.mguh_direct * lim.mguh_power * self._flow[self.engine]
        direct = np.minimum(turbine * lim.mguk_efficiency, lim.mguk_power)
        available = direct + _fading(room, lim.mguk_power - direct, lim, sim.dt / lim.mguk_efficiency)
        auto = self.ers == AUTO
        self._asked = np.where(auto, 0.0, throttle * self._share(sim) * available)
        self._possible = DRIVELINE * (lim.engine_power * power + self._asked)
        average = 1 + DRIVELINE * lim.engine_power * (power - 1) / sim.car.power
        healthy = auto & (MOTOR_WORKS[self.fault] > 0)  # with a dead motor only the engine is left
        cond[:, COND["power"]] *= np.where(healthy, average, self._possible / sim.car.power)

    def _brake(self, sim, cond, press) -> None:
        normal = sim.car.brake_front
        self.bias_now = self.bias - self.migration * (1 - press)
        cond[:, COND["brake_front"]] *= self.bias_now / normal
        cond[:, COND["brake_rear"]] *= (1 - self.bias_now) / (1 - normal)
        if self._blending:
            cond[:, COND["brake_rear"]] *= self._blend(sim, press * sim.car.brake_force * (1 - self.bias_now))

    def _blend(self, sim, demand) -> np.ndarray:
        """Rear braking (friction and motor) as a share of the driver's demand (N).

        The motor answers at once. The friction brakes aim for the rest of the demand and follow with a first-order
        lag, averaged over the control step. A lag shorter than the 0.05 s step shows only as that average.
        """
        dt, works, yields = sim.dt, MOTOR_WORKS[self.fault], FRICTION_YIELDS[self.fault]
        motor = np.minimum(self._recoverable(sim) / np.maximum(np.abs(sim.v), 1.0), demand)
        target = demand - yields * motor
        lag = np.where(self.fault == BYPASS, 0.0, self.params.response_s)
        left = np.exp(-dt / np.maximum(lag, 1e-9))
        behind = self._friction - target
        self._friction = target + behind * left
        total = target + behind * (lag / dt) * (1 - left) + works * motor
        perfect = (lag == 0) & (works == yields)
        return np.where(perfect | (demand <= 0), 1.0, total / np.maximum(demand, 1e-9))

    def _recoverable(self, sim) -> np.ndarray:
        """W the motor would take from the rear axle now, as the brake controller expects it."""
        lim = self._limits
        book = self._book(sim)
        room = np.minimum(lim.store_capacity - book.charge, lim.harvest_limit - book.harvested)
        power = _fading(room, lim.mguk_power, lim, sim.dt * lim.mguk_efficiency)
        if not sim.wearing:
            power = np.where(self.ers == AUTO, lim.mguk_power, power)  # no battery is followed: never full
        return RECOVERS[self.ers] * power

    def _make_plans(self) -> None:
        """One deployment plan per circuit, padded to the same length."""
        from .batch import cached_profile  # here, because batch.py may come to import this module

        sim = self._sim
        plans = [lap_plan(track, sim.car, cached_profile(name, sim.car), self._base[0]) for name, track in zip(sim.names, sim.tracks)]
        self._cost = np.full((len(plans), max(len(t.s) for t in sim.tracks)), np.inf)
        for row, plan in zip(self._cost, plans):
            row[: len(plan.cost)] = plan.cost
        income = np.array([plan.income for plan in plans])
        self._plan = self._cost <= income[:, None]
        braked = np.array([plan.braked for plan in plans])  # with a direct feed the rest never sees the battery
        self._budget = Budget(np.where(self._limits.mguh_direct > 0, braked[sim.track_id], income[sim.track_id]), self._limits.store_capacity, self._limits.deploy_limit)

    # ---------------------------------------------------------------- telemetry

    @property
    def harvest_w(self) -> np.ndarray:
        """W the motor took from the rear brakes in the last step; 0 where no battery is simulated."""
        if not self._sim.wearing:
            return self.store.harvest_w
        out = self._sim.condition.outputs
        return out.ers_drive_power - out.ers_power

    def channels(self) -> tuple[Channel, ...]:
        numbered = lambda names: ", ".join(f"{i} {name}" for i, name in enumerate(names))
        return (
            Channel("engine_mode", "engine", "", numbered(ENGINE_MODES), lambda p: self.engine),
            Channel("ers_mode", "ERS", "", numbered(ERS_MODES), lambda p: self.ers),
            Channel("brake_bias", "brakes", "%", "share of braking asked of the front axle", lambda p: 100 * self.bias_now),
            Channel("ers_harvest", "ERS", "kW", "recovered from the rear axle in braking", lambda p: self.harvest_w / 1e3),
        )


class _Store:
    """Battery of the cars without a condition model; the same rules as `use_ers` in car/condition_kernel.py."""

    def __init__(self, n: int):
        self.charge, self.deployed, self.harvested = np.zeros((3, n))  # J; the last two since the line
        self.drive_w, self.harvest_w, self.turbine_w = np.zeros((3, n))  # W during the last step

    def renew(self, c: int, charge: float) -> None:
        self.charge[c] = charge
        for values in (self.deployed, self.harvested, self.drive_w, self.harvest_w, self.turbine_w):
            values[c] = 0.0

    def new_lap(self, cars: np.ndarray) -> None:
        self.deployed[cars] = self.harvested[cars] = 0.0

    def move(self, dt: float, cars: np.ndarray, drive, harvest, turbine, lim) -> None:
        """Book one step: W at the motor for `drive` and `harvest`, W into the battery for `turbine` (MGU-H)."""
        self.drive_w, self.harvest_w = np.where(cars, drive, 0.0), np.where(cars, harvest, 0.0)
        direct = np.minimum(lim.mguh_direct * turbine, self.drive_w / lim.mguk_efficiency)  # W past the battery
        turbine, taken = turbine - direct, self.drive_w / lim.mguk_efficiency * dt - direct * dt
        stored = self.harvest_w * lim.mguk_efficiency * dt
        charge = self.charge - taken + stored
        self.turbine_w = np.where(cars, _fading(lim.store_capacity - charge, turbine, lim, dt), 0.0)
        self.charge = charge + self.turbine_w * dt
        self.deployed, self.harvested = self.deployed + taken, self.harvested + stored


@dataclass(frozen=True)
class _Limits:
    """The ConditionParams needed here, as arrays over cars."""
    engine_power: np.ndarray
    mguk_power: np.ndarray
    mguk_efficiency: np.ndarray
    mguh_power: np.ndarray
    deploy_limit: np.ndarray
    harvest_limit: np.ndarray
    store_capacity: np.ndarray
    ers_taper: np.ndarray
    mguh_direct: np.ndarray


def _limits(params: list[ConditionParams]) -> _Limits:
    return _Limits(*(np.array([getattr(p, name) for p in params], dtype=float) for name in _Limits.__dataclass_fields__))


def _fading(room, power, lim: _Limits, joules_per_watt) -> np.ndarray:
    """`power`, fading out as the energy left (room, J) runs out, and never more than that energy allows."""
    room = np.maximum(room, 0.0)
    return np.minimum(power * np.minimum(1.0, room / lim.ers_taper), room / joules_per_watt)


def _code(what: str, name: str, names: tuple[str, ...]) -> int:
    if name not in names:
        raise ValueError(f"unknown {what} {name!r}; choose from {', '.join(names)}")
    return names.index(name)


def _within(name: str, value: float, low: float, high: float) -> float:
    if not low <= value <= high:  # also catches NaN
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return float(value)
