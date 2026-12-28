"""Damage, punctures and mechanical failures (sim/damage.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.cooling import Cooling
from f1sim.sim.damage import REASONS, Damage, DamageParams
from f1sim.sim.dynamics import COND, FORCE
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.pressure import Pressures
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.wheels import FL, RR, Wheels
from f1sim.track.catalog_v2 import CIRCUITS

NEVER = dict(engine=0.0, gearbox=0.0, brakes=0.0, hydraulics=0.0, puncture=0.0, worn_puncture=0.0)
RACE_KM = 305


def make(n=1, seed=0, others=(), wearing=False, **params):
    damage = Damage(DamageParams(**{**NEVER, **params}), seed=seed)
    return BatchSim(["Spielberg"], n, "f1-2025", wearing=wearing, effects=[*others, damage]), damage


def felt(sim, damage):
    cond = np.tile(sim.cond[0], (sim.n_cars, 1))
    damage.before(sim, cond, np.zeros((sim.n_cars, 2)))
    return {name: cond[:, i] for name, i in COND.items()}


def cover(sim, damage, km, active=None):
    """Distance without the driving: one kilometre a step."""
    sim.v[:], sim.dt = 50.0, 20.0
    active = np.ones(sim.n_cars, dtype=bool) if active is None else active
    for _ in range(km):
        damage.after(sim, np.zeros((sim.n_cars, 2)), active)


def rest(sim, damage, seconds):
    """Time passes, nothing moves."""
    for _ in range(round(seconds / sim.dt)):
        damage.after(sim, np.zeros((sim.n_cars, 2)), np.ones(sim.n_cars, dtype=bool))


def strike(sim, damage, wheels, newtons, wheel=FL, seconds=1.0):
    wheels.strike = np.zeros((sim.n_cars, 4))
    wheels.strike[0, wheel] = newtons
    for _ in range(round(seconds / sim.dt)):
        damage.after(sim, np.zeros((sim.n_cars, 2)), np.ones(sim.n_cars, dtype=bool))


# ---------------------------------------------------------------- nothing happens

def test_without_rates_a_lap_is_bit_identical():
    def drive(effects):
        sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=effects)
        sim.fit(0, fuel=10, tyre_temp=95)
        sim.place(0, s=0.0)
        driver, path = ExpertDriver(sim, margin=0.93), []
        for _ in range(int(80 / sim.dt)):
            sim.step(driver.act())
            path.append([getattr(sim, k)[0] for k in ("x", "y", "v", "vy", "heading", "yaw_rate", "steer")])
        assert sim.laps[0] >= 1
        return np.array(path)
    plain = drive([Wheels(), Pressures()])
    damaged = drive([Wheels(), Pressures(), Damage(DamageParams(**NEVER))])
    np.testing.assert_array_equal(damaged, plain)


def test_clean_laps_on_every_circuit_damage_nothing():
    names = sorted(CIRCUITS)
    damage = Damage(DamageParams(**NEVER))
    sim = BatchSim(names, len(names), "f1-2025", effects=[Wheels(), damage])
    driver = ExpertDriver(sim, margin=0.98)
    while (sim.laps < 1).any() and sim.t.max() < 200:
        sim.step(driver.act())
    assert (sim.laps >= 1).all()
    assert (damage.suspension == 1).all() and not damage.stopped.any()


# ---------------------------------------------------------------- contact

def test_a_hit_at_the_front_costs_front_downforce_and_one_at_the_rear_rear_downforce():
    sim, damage = make(3)
    damage.hit(np.array([0, 1]), np.array([9.0, 9.0]), np.array([True, False]))
    cond = felt(sim, damage)
    assert cond["lift_front"][0] < 1 and cond["lift_rear"][0] == 1
    assert cond["lift_front"][1] == 1 and cond["lift_rear"][1] < 1
    assert cond["lift_front"][2] == cond["lift_rear"][2] == cond["drag"][2] == 1
    assert 1 < cond["drag"][0] < 1.1 and 1 < cond["drag"][1] < 1.1


def balance(front):
    """rad by which the front tyres slip more than the rear ones in a fast steady bend."""
    sim, damage = make()
    sim.free_drive = True
    sim.place(0, s=300.0, speed=60.0)
    if front is not None:
        damage.hit(np.array([0]), np.array([13.0]), np.array([front]))
    for _ in range(12):
        sim.step(np.array([[0.35, 0.25]]))
    slip = np.abs(sim.force[0, [FORCE["slip_front"], FORCE["slip_rear"]]])
    return slip[0] - slip[1]


def test_a_broken_nose_makes_the_car_understeer_and_a_broken_floor_oversteer():
    assert balance(front=True) > balance(None) > balance(front=False)


def test_damage_grows_with_the_hit_adds_up_and_has_a_cap():
    sim, damage = make(4)
    damage.hit(np.arange(4), np.array([1.0, 6.0, 10.0, 1000.0]), np.ones(4, dtype=bool))
    lift = felt(sim, damage)["lift_front"]
    assert lift[0] == 1 > lift[1] > lift[2] > lift[3] == pytest.approx(1 - damage.params.nose_loss)
    for _ in range(50):
        rest(sim, damage, 3.0)
        damage.hit(np.array([1]), np.array([6.0]), np.array([True]))
    assert felt(sim, damage)["lift_front"][1] == pytest.approx(lift[3])


def test_one_long_push_counts_as_one_hit_at_its_hardest():
    sim, damage = make(2)
    damage.hit(np.array([1]), np.array([6.0]), np.array([True]))
    for severity in (4.0, 6.0, *[4.0] * 40):  # two cars leaning on each other for two seconds
        rest(sim, damage, sim.dt)
        damage.hit(np.array([0]), np.array([severity]), np.array([True]))
    assert damage.nose[0] == pytest.approx(damage.nose[1]) and damage.nose[0] > 0


def test_hard_contact_can_puncture_a_tyre_at_the_end_that_was_hit():
    pressures = Pressures()
    sim, damage = make(200, others=[pressures], wearing=True)
    damage.hit(np.arange(200), np.full(200, 13.0), np.arange(200) < 100)
    cover(sim, damage, 1)
    flat = pressures.punctured
    assert 10 < flat[:100, :2].any(axis=1).sum() < 90 and 10 < flat[100:, 2:].any(axis=1).sum() < 90
    assert not flat[:100, 2:].any() and not flat[100:, :2].any()


# ---------------------------------------------------------------- kerbs

def test_only_strikes_above_the_threshold_wear_the_suspension_of_that_wheel():
    wheels = Wheels()
    sim, damage = make(others=[wheels])
    strike(sim, damage, wheels, damage.params.strike_from)
    assert (damage.suspension == 1).all()
    strike(sim, damage, wheels, damage.params.strike_from + 1000)
    assert damage.suspension[0, FL] < 1 and (damage.suspension[0, 1:] == 1).all()
    cond = felt(sim, damage)
    assert cond["grip_front"][0] < 1 and cond["grip_rear"][0] == 1


def test_a_suspension_that_is_worn_out_stops_the_car():
    wheels = Wheels()
    sim, damage = make(2, others=[wheels])
    strike(sim, damage, wheels, 7000.0, wheel=RR, seconds=60)
    assert damage.suspension[0, RR] == 0
    assert damage.stopped.tolist() == [True, False] and damage.reason == ("suspension", "")


def test_without_wheels_or_pressures_there_is_nothing_to_break_there():
    sim, damage = make(20, puncture=10.0)
    cover(sim, damage, 20)
    assert (damage.suspension == 1).all() and not damage.stopped.any()


# ---------------------------------------------------------------- punctures

def test_worn_tyres_puncture_far_more_often():
    def flat(wear):
        pressures = Pressures()
        sim, damage = make(300, others=[pressures], wearing=True, worn_puncture=2e-3)
        sim.condition.state.wear_front[:] = wear
        cover(sim, damage, 20)
        assert not pressures.punctured[:, 2:].any()
        return pressures.punctured.any(axis=1).mean()
    assert flat(0.5) < 0.01 < flat(1.0) < 0.3 < flat(1.3)


def test_the_more_worn_tyre_of_an_axle_goes_first():
    wheels, pressures = Wheels(), Pressures()
    sim, damage = make(300, others=[wheels, pressures], wearing=True, worn_puncture=2e-3)
    sim.condition.state.wear_front[:] = 1.0
    wheels._d_wear[:, 0] = 0.15
    cover(sim, damage, 10)
    left, right = pressures.punctured[:, :2].sum(axis=0)
    assert left > 5 * max(right, 1)


# ---------------------------------------------------------------- failures

def test_about_one_car_in_twenty_five_stops_in_a_race():
    sim, damage = make(4000, **{k: getattr(DamageParams(), k) for k in ("engine", "gearbox", "brakes", "hydraulics")})
    cover(sim, damage, RACE_KM)
    assert 0.03 < damage.stopped.mean() < 0.05
    limping = damage.failed.any(axis=1) & ~damage.stopped
    assert 0.015 < limping.mean() < 0.04
    stops = [damage.reason.count(name) for name in ("engine", "gearbox", "hydraulics", "brakes")]
    assert stops[0] > 2 * max(stops[1:])


def test_the_same_seed_gives_the_same_failures_and_another_seed_others():
    def story(seed):
        sim, damage = make(50, seed=seed, engine=0.01, gearbox=0.01)
        cover(sim, damage, 60)
        return damage.reason, damage.failed.tolist()
    assert story(3) == story(3) != story(4)


def test_what_happens_to_one_car_does_not_change_the_luck_of_another():
    def stops_at(n, others_drive):
        sim, damage = make(n, seed=5, engine=0.02, puncture=0.05)
        active = np.arange(n) == 0
        if others_drive:
            active[:] = True
            damage.hit(np.arange(1, n), np.full(n - 1, 13.0), np.ones(n - 1, dtype=bool))
            damage.renew(sim, 1)
        for km in range(1000):
            cover(sim, damage, 1, active)
            if damage.stopped[0]:
                return km, damage.reason[0]
    alone = stops_at(4, others_drive=False)
    assert alone is not None
    assert alone == stops_at(4, others_drive=True) == stops_at(9, others_drive=True)


def test_an_engine_that_is_too_hot_fails_more_often():
    def failures(above):
        cooling = Cooling()
        sim, damage = make(500, others=[cooling], wearing=True, engine=0.002)
        cooling.coolant[:] = cooling.params.limit + above
        cover(sim, damage, 20)
        return damage.failed[:, 0].sum()
    usual = failures(-5)
    assert usual > 5 and failures(15) > 2 * usual


def test_failures_cost_power_or_brakes_and_a_stopped_car_has_no_power():
    sim, damage = make(300, engine=0.02, brakes=0.02)
    cover(sim, damage, 40)
    cond = felt(sim, damage)
    engine, brakes = damage.failed[:, 0], damage.failed[:, 2]
    limping = ~damage.stopped
    assert (cond["power"][damage.stopped] == 0).all()
    assert (cond["power"][limping & engine] < 1).all() and (cond["power"][limping & ~engine] == 1).all()
    assert (cond["brake_front"][limping & brakes] < 1).all() and (cond["brake_front"][~brakes] == 1).all()
    assert (limping & engine).any() and (limping & brakes).any() and damage.stopped.any()


def test_cars_that_do_not_drive_do_not_fail():
    sim, damage = make(50, engine=1.0)
    cover(sim, damage, 20, np.zeros(50, dtype=bool))
    assert not damage.failed.any()


# ---------------------------------------------------------------- repair

def test_a_pit_stop_replaces_the_nose_only_and_takes_longer_for_it():
    wheels = Wheels()
    sim, damage = make(2, others=[wheels])
    strike(sim, damage, wheels, 7000.0, seconds=0.1)
    for front in (True, False):
        damage.hit(np.array([0]), np.array([12.0]), np.array([front]))
    assert damage.repair(1) == 0
    assert damage.repair(0) == damage.params.nose_change_s
    cond = felt(sim, damage)
    assert cond["lift_front"][0] == 1 and cond["lift_rear"][0] < 1 and damage.suspension[0, FL] < 1
    assert damage.repair(0) == 0


def test_a_scratch_is_not_worth_a_new_nose():
    sim, damage = make()
    damage.hit(np.array([0]), np.array([damage.params.hit_from + 0.1]), np.array([True]))
    before = felt(sim, damage)["lift_front"][0]
    assert damage.repair(0) == 0 and felt(sim, damage)["lift_front"][0] == before < 1


def test_placing_a_car_makes_it_whole():
    wheels = Wheels()
    sim, damage = make(2, others=[wheels], engine=1.0)
    strike(sim, damage, wheels, 7000.0, seconds=60)
    damage.hit(np.array([0, 0]), np.array([12.0, 12.0]), np.array([True, False]))
    cover(sim, damage, 30)
    assert damage.stopped.all()
    sim.place(0, s=0.0)
    cond = felt(sim, damage)
    assert all(cond[k][0] == 1 for k in ("lift_front", "lift_rear", "drag", "power", "grip_front", "brake_front"))
    assert damage.stopped.tolist() == [False, True] and damage.reason[0] == "" and not damage.failed[0].any()


# ---------------------------------------------------------------- reading and refusing

def test_the_telemetry_shows_it():
    sim, damage = make(2, others=[Wheels()])
    log = Telemetry(sim)
    damage.hit(np.array([1]), np.array([10.0]), np.array([True]))
    sim.step(np.zeros((2, 2)))
    log.record()
    whole, broken = log.latest(0), log.latest(1)
    assert whole["damage_nose"] == 0 < broken["damage_nose"] <= 100
    assert broken["suspension_fl"] == 100 and REASONS[int(broken["failure"])] == ""


@pytest.mark.parametrize("bad", [{"engine": -1.0}, {"stops": 1.5}, {"puncture": np.nan}, {"nose_loss": 1.0},
                                 {"strike_life": 0.0}, {"limp_power": 2.0}, {"hit_full": 1.0}])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        DamageParams(**bad)


def test_a_hit_needs_one_severity_and_one_side_per_car():
    _, damage = make(3)
    with pytest.raises(ValueError):
        damage.hit(np.array([0, 1]), np.array([5.0]), np.array([True, False]))


def test_the_racing_line_over_the_kerbs_of_jeddah_does_not_wear_the_corrected_car_out():
    from f1sim.race.sessions import RealSimulator, field_of, new_entries

    race, control, drivers = RealSimulator(field_of(new_entries(1), 1))._open("Jeddah", [0], 3, 1)
    wheels = race.damage._wheels
    while race.laps_done[0] < 2:
        race.step(drivers.act())
        control.update()
    assert wheels.worst[0].max() > 7000 and (race.damage.suspension[0] == 1).all()
