"""What a hit breaks on the corrected car (sim/crash.py), and that the older cars keep their rule."""
import numpy as np
import pytest

from f1sim.race.contact import TOUCH, resolve_contacts
from f1sim.race.race import Race
from f1sim.sim.batch import BatchSim
from f1sim.sim.crash import FLOOR, NOSE, CrashParams, parts_hit
from f1sim.sim.damage import Damage, DamageParams
from f1sim.sim.full import all_effects
from f1sim.sim.pressure import Pressures
from f1sim.sim.runoff import RunOff, into_barriers
from f1sim.sim.wheels import FL, FR, RL, RR, Wheels

NEVER = dict(engine=0.0, gearbox=0.0, brakes=0.0, hydraulics=0.0, puncture=0.0, worn_puncture=0.0)
P = CrashParams()
CAR = "f1-2025-calibrated"
SHAPE = dict(front_axle=1.97, rear_axle=-1.63, half_width=1.0)
ONE = np.ones(2)


def touch(gap, side=0.0, speeds=(50.0, 40.0), sideways=(0.0, 0.0)):
    """Car 0 behind (or beside) car 1: `gap` and `side` m from middle to middle. The rows of TOUCH as dicts."""
    done = resolve_contacts(np.array([0.0, gap]), np.array([0.0, side]), np.zeros(2), np.array(speeds), np.array(sideways), np.zeros(2),
                            800 * ONE, 1200 * ONE, 5.6 * ONE, 2.0 * ONE, np.zeros(2, dtype=int), np.ones(2, dtype=bool))
    return [dict(zip(TOUCH, row)) for row in done.touch]


def hit(crush, ahead, left, along, wall=False, n=1, **params):
    damage = Damage(DamageParams(sided=True, **NEVER), crash=CrashParams(**params))
    sim = BatchSim(["Spielberg"], n, CAR, wearing=True, effects=[Pressures(), Wheels(), damage])
    damage.struck(sim, np.arange(n), np.tile([crush, ahead, left, along], (n, 1)), wall)
    return sim, damage


# ---------------------------------------------------------------- how hard, and where

def test_two_cars_nose_to_tail_share_the_energy_of_their_contact():
    behind, ahead = touch(5.4)
    assert behind["crush"] == pytest.approx(ahead["crush"]) and 4.8 < behind["crush"] < 5.0  # 10 m/s, a little of it bounces back
    assert behind["ahead"] > 2.5 and ahead["ahead"] < -2.5 and behind["along"] == ahead["along"] == 1.0


def test_two_cars_side_by_side_touch_with_their_sides():
    left_of, right_of = touch(0.0, side=-1.95, speeds=(60.0, 60.0), sideways=(-2.0, 0.0))
    assert left_of["along"] == right_of["along"] == 0.0
    assert left_of["left"] < 0 < right_of["left"] and 0.8 < left_of["crush"] < 1.05


@pytest.mark.parametrize("ahead, left, along, wall, parts, tyres", [
    (2.8, 0.0, 1.0, False, {NOSE}, set()),
    (2.8, 0.9, 1.0, False, {NOSE, 2 + FL}, {FL}),
    (-2.8, 0.0, 1.0, False, {FLOOR}, set()),
    (-2.8, -0.9, 1.0, False, {FLOOR, 2 + RR}, {RR}),
    (0.1, 1.0, 0.0, False, {2 + FL, 2 + RL}, {FL, RL}),
    (1.9, -1.0, 0.0, False, {2 + FR}, {FR}),
    (1.0, 1.0, 0.0, False, {FLOOR}, set()),
    (2.7, 1.0, 0.0, False, {NOSE}, set()),
    (-2.7, 1.0, 0.0, False, {FLOOR, 2 + RL}, {RL}),
    (2.8, 1.0, 0.1, True, {NOSE, 2 + FL}, {FL}),
    (-2.8, -1.0, 0.1, True, {FLOOR, 2 + RR}, {RR}),
])
def test_the_part_that_was_touched_takes_the_hit(ahead, left, along, wall, parts, tyres):
    got, cut = parts_hit(P, 5.0, ahead, left, along, wall, **SHAPE)
    assert set(np.flatnonzero(got)) == parts and set(np.flatnonzero(cut)) == tyres
    assert max(got.max(), cut.max(initial=0)) <= 5.0


def test_a_side_by_side_rub_leaves_wing_and_floor_whole():
    _, damage = hit(2.0, 0.0, 1.0, 0.0)
    assert damage.nose[0] == damage.floor[0] == 0 and (damage.suspension == 1).all() and not damage.stopped[0]


# ---------------------------------------------------------------- how much

def test_damage_grows_with_the_energy_and_a_light_tap_leaves_a_scratch_at_most():
    nose = [hit(crush, 2.8, 0.0, 1.0)[1].nose[0] for crush in (0.9, 2.0, 3.0, 4.0, 6.0, 9.0)]
    assert nose[0] == 0 < nose[1] < 0.1 and nose[2] < P.nose_urgent < nose[3] and nose[4] == nose[5] == 1
    assert np.diff(nose[1:4], 2)[0] > 0


def test_one_long_push_counts_once_at_its_hardest_and_a_later_one_again():
    sim, damage = hit(3.0, 2.8, 0.0, 1.0)
    once, row = damage.nose[0], np.array([[2.9, 2.8, 0.0, 1.0]])
    for _ in range(40):
        damage.struck(sim, np.array([0]), row)
        damage.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    assert damage.nose[0] == once
    for _ in range(int(1.2 / sim.dt)):
        damage.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    damage.struck(sim, np.array([0]), row)
    assert damage.nose[0] == pytest.approx(once + P.broken(np.full(6, 2.9))[NOSE])


def test_a_small_loss_costs_next_to_nothing_and_a_large_one_what_it_did_before():
    sim, damage = hit(0.0, 2.8, 0.0, 1.0, n=3)
    damage.nose[:] = 0.0, 0.2, 1.0
    cond = np.tile(sim.cond[0], (3, 1))
    damage.before(sim, cond, np.zeros((3, 2)))
    from f1sim.sim.dynamics import COND
    lift = cond[:, COND["lift_front"]] / cond[0, COND["lift_front"]]
    assert lift[1] > 0.975 and lift[2] == pytest.approx(1 - damage.params.nose_loss)


def test_a_barrier_gives_way_and_spares_the_car():
    assert against_barrier(9.0, np.pi / 2)[1].nose[0] > against_barrier(9.0, np.pi / 2, barrier_takes=0.8)[1].nose[0] > 0


def test_a_hard_hit_on_a_wheel_breaks_its_suspension_and_stops_the_car():
    _, damage = hit(P.wheel_full, 1.97, 1.0, 0.0)
    assert damage.suspension[0, FL] == 0 and (damage.suspension[0, 1:] == 1).all()
    assert damage.stopped[0] and damage.reason == ("crash damage",)


def test_a_car_goes_on_without_its_front_wing_but_not_without_its_rear_wing():
    assert not hit(P.floor_full, 2.8, 0.0, 1.0)[1].stopped[0]
    assert hit(P.floor_full, -2.8, 0.0, 1.0)[1].stopped[0]


def test_only_the_tyre_that_was_touched_can_be_cut():
    sim, damage = hit(6.0, -1.7, 1.0, 0.0, n=300, cut=0.05)
    damage.after(sim, np.zeros((300, 2)), np.ones(300, dtype=bool))
    flat = damage._pressures.punctured
    assert 0.12 < flat[:, RL].mean() < 0.30 and not flat[:, [FL, FR, RR]].any()


def test_renewed_it_is_whole():
    sim, damage = hit(6.0, 2.8, 0.9, 1.0)
    damage.renew(sim, 0)
    assert damage.nose[0] == 0 and (damage.suspension == 1).all() and not damage._crushed.any() and not damage._cut.any()


def test_impossible_numbers_are_refused():
    for wrong in (dict(cut=-1.0), dict(barrier_takes=1.0), dict(wreck=float("nan")), dict(nose_full=0.5)):
        with pytest.raises(ValueError):
            CrashParams(**wrong)


# ---------------------------------------------------------------- barriers

def against_barrier(speed, turned, **params):
    damage = Damage(DamageParams(**NEVER), crash=CrashParams(**params))
    sim = BatchSim(["Monza"], 1, CAR, effects=[damage, RunOff()])
    sim.free_drive = True
    sim.place(0, 300.0, 0.0, speed=speed)
    barrier = sim.runoff.barrier[0, sim.near[0], 0]
    theta = sim._theta[0, sim.near[0]]
    over = sim.left[0] + barrier - 0.4 - sim.lateral[0]
    sim.x[0], sim.y[0], sim.heading[0] = sim.x[0] - over * np.sin(theta), sim.y[0] + over * np.cos(theta), theta + turned
    sim.relocate(0)
    return bool(into_barriers(sim, 12.0)[0]), damage


def test_brushing_a_barrier_is_survived_and_running_into_it_is_not():
    out, damage = against_barrier(50.0, 0.04)
    assert not out and not damage.stopped[0] and damage.nose[0] < 0.1
    out, damage = against_barrier(20.0, np.pi / 2)
    assert out and damage.nose[0] == 1


# ---------------------------------------------------------------- races

def test_only_the_corrected_cars_have_it():
    find = lambda corrected: next(e for e in all_effects(corrected=corrected) if isinstance(e, Damage))
    assert find(True).crash is not None and find(False).crash is None and find(False).params == DamageParams()


def test_a_stop_for_a_wing_alone_needs_laps_that_pay_for_it():
    assert P.pays(0.4, 30, 27.0) and not P.pays(0.4, 8, 27.0) and not P.pays(0.15, 50, 27.0)


def test_in_a_race_the_one_behind_breaks_its_wing_and_the_one_ahead_its_diffuser():
    race = Race("Monza", cars=2, laps=3, car=CAR, wearing=True, fuel=20, effects=[Pressures(), Wheels(), Damage(DamageParams(**NEVER), crash=P)])
    race.place(0, 500.0, 0.0, speed=40.0)
    race.place(1, 493.0, 0.0, speed=48.0)
    for _ in range(20):
        race.step(np.zeros((2, 2)))
    d = race.damage
    assert d.nose[1] > 0 == d.nose[0] and d.floor[0] > 0 == d.floor[1] and race.running.all()


def test_touches_at_walking_pace_do_no_harm_however_often():
    """A queue behind the safety car: up to 7 km/h of difference, again and again, at the tail, the nose and the side."""
    sim, damage = hit(0.0, 2.8, 0.0, 1.0)
    for k in range(60):
        rows = [touch(5.5, side=0.5, speeds=(12.0 + 0.03 * k, 12.0))[0], touch(5.5, side=0.5, speeds=(12.0 + 0.03 * k, 12.0))[1],
                touch(0.0, side=-1.99, speeds=(12.0, 12.0), sideways=(-0.03 * k, 0.0))[0]]
        for row in rows:
            for _ in range(5):
                damage.struck(sim, np.array([0]), np.array([[row[name] for name in TOUCH]]))
        for _ in range(int(1.2 / sim.dt)):
            damage.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    assert damage.nose[0] == damage.floor[0] == 0 and (damage.suspension == 1).all() and not damage._pressures.punctured.any()
