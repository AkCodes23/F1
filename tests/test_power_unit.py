"""Engine and ERS modes, brake bias and brake-by-wire (sim/power_unit.py)."""
import numpy as np
import pytest

from f1sim.car.condition_params import ConditionParams
from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim, cached_profile
from f1sim.sim.power_unit import ERS_MODES, PowerUnit, PowerUnitParams, deployment_plan
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.wearing import DRIVELINE
from f1sim.track.road import load_road

CAR = CARS["f1-2025"]
LIMITS = ConditionParams()
BOTH = pytest.mark.parametrize("wearing", [False, True])


def make(n, wearing=False, params=PowerUnitParams(), **fit):
    """n cars side by side on flat asphalt without edges."""
    unit = PowerUnit(params)
    sim = BatchSim(["Monza"], n, CAR, plain=True, wearing=wearing, effects=[unit])
    sim.free_drive = True
    for c in range(n):
        if wearing:
            sim.fit(c, **{"fuel": 30, "tyre_temp": 100, **fit})
        sim.place(c, s=0)
    return sim, unit


def launch(sim, speed):
    for c in range(sim.n_cars):
        sim.place(c, s=0, speed=speed)


def press(sim, pedal, steps=1):
    for _ in range(steps):
        sim.step(np.tile([0.0, pedal], (sim.n_cars, 1)))


def force(sim, name):
    from f1sim.sim.dynamics import FORCE
    return sim.force[:, FORCE[name]]


def rear_share(sim):
    """Rear braking against front braking, as a share of what the standard balance gives."""
    return force(sim, "brake_rear_w") / force(sim, "brake_front_w") * CAR.brake_front / (1 - CAR.brake_front)


# -------------------------------------------------------------------- defaults

def history(sim, cars, steps=160):
    rng, rows = np.random.default_rng(1), []
    for k in range(steps):
        pedal = 1.0 if k % 80 < 55 else -rng.uniform(0.2, 1.0)
        sim.step(np.tile([rng.uniform(-0.1, 0.1), pedal], (sim.n_cars, 1)))
        row = [sim.x[cars], sim.v[cars], sim.yaw_rate[cars], sim.force[cars].ravel()]
        rows.append(np.concatenate(row + ([v[cars] for v in sim.condition.state] if sim.wearing else [])))
    return np.array(rows)


@BOTH
def test_defaults_change_nothing_at_all(wearing):
    bare = BatchSim(["Monza"], 2, CAR, wearing=wearing)
    fitted = BatchSim(["Monza"], 2, CAR, wearing=wearing, effects=[PowerUnit()])
    bare.free_drive = fitted.free_drive = True
    assert np.array_equal(history(bare, [0, 1]), history(fitted, [0, 1]), equal_nan=True)


@BOTH
def test_a_car_left_alone_is_unchanged_by_the_settings_of_others(wearing):
    alone, (mixed, unit) = make(2, wearing)[0], make(2, wearing)
    unit.set_mode(1, engine="save", ers="balanced")
    unit.set_bias(1, front=0.62, migration=0.05)
    unit.set_fault(1, "stuck")
    assert np.array_equal(history(alone, [0]), history(mixed, [0]), equal_nan=True)


# -------------------------------------------------------------------- modes

def test_engine_modes_trade_power_against_fuel():
    sim, unit = make(3, wearing=True)
    unit.set_mode(slice(None), ers="off")
    for c, mode in enumerate(("save", "standard", "push")):
        unit.set_mode(c, engine=mode)
    launch(sim, 60)
    press(sim, 1.0)
    power = force(sim, "engine_w").copy()
    press(sim, 1.0, 100)
    burnt = 30 - sim.condition.state.fuel
    assert power / power[1] == pytest.approx([0.94, 1.0, 1.02], rel=1e-3)
    assert sim.v[0] < sim.v[1] < sim.v[2]
    assert burnt / burnt[1] == pytest.approx([0.90, 1.0, 1.0], rel=0.02)  # gears change at slightly different moments


@BOTH
def test_only_deploying_adds_power(wearing):
    sim, unit = make(3, wearing)
    for c, mode in enumerate(("deploy", "harvest", "off")):
        unit.set_mode(c, ers=mode)
    launch(sim, 60)
    press(sim, 1.0)
    power = force(sim, "engine_w")
    share = (LIMITS.engine_power + LIMITS.mguk_power) / LIMITS.engine_power
    assert power[0] / power[1] == pytest.approx(share, rel=1e-3)
    assert power[1] == pytest.approx(power[2], rel=1e-9)


def test_deploy_is_the_rule_a_wearing_car_has_anyway():
    sim, unit = make(2, wearing=True)
    unit.set_mode(1, ers="deploy")
    launch(sim, 40)
    press(sim, 1.0, 60)
    assert sim.v[0] == sim.v[1] and sim.condition.state.charge[0] == sim.condition.state.charge[1]


@BOTH
def test_every_mode_but_off_recovers_in_braking(wearing):
    sim, unit = make(4, wearing, charge=1e6) if wearing else make(4)
    for c, mode in enumerate(ERS_MODES[1:5]):
        unit.set_mode(c, ers=mode)
    launch(sim, 70)
    if not wearing:
        unit.store.charge[:] = 1e6
    press(sim, -0.5)
    assert unit.harvest_w == pytest.approx([120e3, 120e3, 120e3, 0.0])


@BOTH
def test_the_energy_books_balance_and_keep_the_limits(wearing):
    sim, unit = make(4, wearing, charge=2e6) if wearing else make(4)
    for c, mode in enumerate(ERS_MODES[1:5]):
        unit.set_mode(c, ers=mode)
    unit.set_mode(2, engine="save")
    launch(sim, 30)
    if not wearing:
        unit.store.charge[:] = 2e6
    book, eff = (sim.condition.state if wearing else unit.store), LIMITS.mguk_efficiency
    for k in range(400):
        before = book.charge.copy()
        press(sim, 1.0 if k % 100 < 70 else -0.6)
        if wearing:
            motor, turbine = sim.condition.outputs.ers_power, sim.condition.outputs.mguh_power
            drive, harvest = np.maximum(motor, 0), np.maximum(-motor, 0)
        else:
            drive, harvest, turbine = unit.store.drive_w, unit.store.harvest_w, unit.store.turbine_w
        assert book.charge - before == pytest.approx(sim.dt * (harvest * eff - drive / eff + turbine), abs=1.0)
        assert np.all((book.charge >= 0) & (book.charge <= LIMITS.store_capacity))
    assert np.all(book.deployed <= LIMITS.deploy_limit) and np.all(book.harvested <= LIMITS.harvest_limit)
    assert book.deployed[2] > 0 and book.deployed[0] == book.deployed[3] == book.harvested[3] == 0


@BOTH
def test_the_wheels_get_exactly_what_engine_and_battery_pay_for(wearing):
    sim, unit = make(5, wearing)
    for c, mode in enumerate(("deploy", "harvest", "balanced", "off", "deploy")):
        unit.set_mode(c, ers=mode)
    unit.set_mode(4, engine="save")
    place = sim.tracks[0].s[np.flatnonzero(unit._plan[0])[0]]
    for c in range(5):
        sim.place(c, s=place, speed=60)  # fast enough for the tyres to take it all, and above 10500 rpm
    press(sim, 1.0)
    motor = sim.condition.outputs.ers_drive_power if wearing else unit.store.drive_w
    engine = LIMITS.engine_power * np.array([1, 1, 1, 1, 0.94])
    assert motor == pytest.approx([120e3, 0, 120e3, 0, 120e3], rel=1e-6)
    assert force(sim, "engine_w") == pytest.approx(DRIVELINE * (engine + motor), rel=1e-6)


def test_a_dead_motor_costs_its_power_without_a_condition_model_too():
    sim, unit = make(3)
    unit.set_fault(1, "lost")
    unit.set_fault(2, "stuck")  # this one still works
    launch(sim, 60)
    press(sim, 1.0)
    expected = [CAR.power, DRIVELINE * LIMITS.engine_power, CAR.power]
    assert force(sim, "engine_w") == pytest.approx(expected, rel=1e-6)


def test_the_plan_spends_a_laps_income_early_on_the_straights():
    track, speed = load_road("Monza", CAR).track, cached_profile("Monza", CAR)
    plan = deployment_plan(track, CAR, speed, LIMITS)
    seconds = np.append(np.diff(track.s), track.length - track.s[-1]) / speed
    spent = seconds[plan].sum() * LIMITS.mguk_power / LIMITS.mguk_efficiency
    assert 1.5e6 < spent <= 1.01 * LIMITS.deploy_limit
    assert not plan[np.argmax(speed)]  # the end of the fastest straight, just before the brakes go on


def test_balanced_deploys_where_the_plan_says():
    sim, unit = make(1, wearing=True)
    unit.set_mode(0, ers="balanced")
    plan = unit._plan[0, : len(sim.tracks[0].s)]
    for wanted in (True, False):
        sim.place(0, s=sim.tracks[0].s[np.flatnonzero(plan == wanted)[0]], speed=60)
        press(sim, 1.0)
        assert (sim.condition.outputs.ers_power[0] > 0) == wanted


def test_placing_a_car_renews_its_battery_and_keeps_its_settings():
    sim, unit = make(1)
    unit.set_mode(0, engine="push", ers="deploy")
    launch(sim, 60)
    press(sim, 1.0, 40)
    assert unit.store.charge[0] < LIMITS.store_capacity
    sim.place(0, s=0)
    assert unit.store.charge[0] == LIMITS.store_capacity and unit.mode(0) == ("push", "deploy")


# -------------------------------------------------------------------- brakes

def test_bias_moves_braking_to_the_axle_it_names():
    sim, unit = make(3)
    for c, front in enumerate((0.50, 0.57, 0.65)):
        unit.set_bias(c, front=front)
    launch(sim, 60)
    press(sim, -0.4)
    front, rear = force(sim, "brake_front_w"), force(sim, "brake_rear_w")
    assert front / (front + rear) == pytest.approx([0.50, 0.57, 0.65], rel=1e-6)


def test_migration_moves_the_balance_back_as_the_pedal_is_released():
    sim, unit = make(1)
    unit.set_bias(0, migration=0.05)
    launch(sim, 60)
    press(sim, -0.2)
    light = unit.bias_now[0]
    press(sim, -1.0)
    assert light == pytest.approx(CAR.brake_front - 0.8 * 0.05) and unit.bias_now[0] == CAR.brake_front


def test_extreme_bias_brakes_worse_because_one_axle_has_no_more_grip():
    sim, unit = make(3)
    unit.set_bias(0, front=0.40)
    unit.set_bias(2, front=0.80)
    launch(sim, 60)
    press(sim, -1.0, 10)
    assert sim.v[0] > sim.v[1] + 0.3 and sim.v[2] > sim.v[1] + 0.3
    assert force(sim, "used_front")[2] > 0.9 > force(sim, "used_rear")[2]


def test_slow_brake_by_wire_lags_and_then_meets_the_demand():
    sim, _ = make(1, params=PowerUnitParams(response_s=0.04))
    launch(sim, 70)
    press(sim, -0.4)
    first = rear_share(sim)[0]
    press(sim, -0.4, 8)
    assert first < 0.8 and rear_share(sim)[0] == pytest.approx(1, abs=0.02)


def test_faults_give_too_much_too_little_or_plain_rear_braking():
    sim, unit = make(4)
    for c, fault in enumerate(("none", "stuck", "lost", "bypass")):
        unit.set_fault(c, fault)
    launch(sim, 60)
    press(sim, -0.4)
    motor = 120e3 / 60 / (0.4 * CAR.brake_force * (1 - CAR.brake_front))
    assert rear_share(sim) == pytest.approx([1, 1 + motor, 1 - motor, 1], rel=1e-6)


def test_a_full_battery_leaves_nothing_for_the_motor_to_do():
    shares = []
    for charge in (1e6, LIMITS.store_capacity):
        sim, unit = make(1, wearing=True, charge=charge)
        unit.set_fault(0, "stuck")
        launch(sim, 60)
        press(sim, -0.4)
        shares.append(rear_share(sim)[0])
    assert shares[0] > 1.2 and shares[1] == pytest.approx(1)


# -------------------------------------------------------------------- input and telemetry

@pytest.mark.parametrize("call", [
    lambda u: u.set_mode(0, engine="party"), lambda u: u.set_mode(0, ers="overcharge"),
    lambda u: u.set_bias(0, front=0.2), lambda u: u.set_bias(0, front=float("nan")),
    lambda u: u.set_bias(0, migration=0.5), lambda u: u.set_fault(0, "fire")])
def test_bad_settings_are_rejected_and_change_nothing(call):
    _, unit = make(1)
    with pytest.raises(ValueError):
        call(unit)
    assert unit.mode(0) == ("standard", "auto") and unit.bias[0] == CAR.brake_front


def test_unknown_cars_and_an_unused_power_unit_are_rejected():
    _, unit = make(1)
    with pytest.raises(IndexError):
        unit.set_mode(5, ers="off")
    with pytest.raises(RuntimeError, match="BatchSim"):
        PowerUnit().set_bias(0, front=0.6)


@pytest.mark.parametrize("bad", [{"save_power": 1.1}, {"push_power": 0.9}, {"push_flow": 1.1}, {"save_flow": 0},
                                 {"response_s": -1}, {"response_s": float("nan")}])
def test_bad_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        PowerUnitParams(**bad)


@BOTH
def test_settings_show_in_the_telemetry(wearing):
    sim, unit = make(2, wearing, charge=1e6) if wearing else make(2)
    unit.set_mode(1, engine="push", ers="harvest")
    unit.set_bias(1, front=0.60)
    launch(sim, 60)
    if not wearing:
        unit.store.charge[:] = 1e6
    log = Telemetry(sim)
    press(sim, -0.5)
    log.record()
    names, last = [ch.name for ch in log.channels], log.latest(1)
    assert len(names) == len(set(names))
    assert (last["engine_mode"], last["ers_mode"]) == (2, 1)
    assert last["brake_bias"] == pytest.approx(60) and last["ers_harvest"] == pytest.approx(120)


def test_a_change_of_weather_keeps_modes_and_faults_apart_from_the_engine():
    from f1sim.sim.weather import Sky, Weather
    unit, sky = PowerUnit(), Sky(Weather())
    sim = BatchSim(["Monza"], 1, CARS["f1-2025"], wearing=True, effects=[sky, unit])
    usual = sim.condition.car_params[0]
    unit.set_mode(0, engine="push")
    unit.set_fault(0, "lost")
    sky.change(air_temp=31.0)
    unit.set_mode(0, engine="standard")
    unit.set_fault(0, "none")
    now = sim.condition.car_params[0]
    assert (now.engine_power, now.mguk_power, now.air_temp) == (usual.engine_power, usual.mguk_power, 31.0)
