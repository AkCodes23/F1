"""What a race driver has to know besides driving: damage, penalties, orders, one move, and other people's reaction time."""
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from f1sim.car.race_car import CORRECTED
from f1sim.race.awareness import GROUPS, SIZE
from f1sim.race.reaction import REACTION_S
from f1sim.rl import damaged, moments
from f1sim.rl.drills import DrillExam
from f1sim.rl.racing import CHARGE_WORTH, FUEL_COST, MATE_HIT, RacingEpisodes
from f1sim.rl.stewards import SECOND_COST, STRIKE_COST

ALL = ("weather", "controls", "flags", "aware")
NAMES = [name for name, _ in GROUPS]


def told(f, name):
    first = sum(n for _, n in GROUPS[:NAMES.index(name)])
    return f.aware.look()[:, first:first + dict(GROUPS)[name]]


def quiet(mix="race", cars=5, seed=0):
    """A race in which nothing is broken, nobody has a penalty or a team-mate, and no flag is out."""
    f = RacingEpisodes("Spielberg", cars, np.random.default_rng(seed), CORRECTED, extras=ALL, mix=mix)
    f.mix.draw = lambda rng, alone: moments.FIRST
    f.begin()
    t, d = f.aware.told, f.trouble.damage
    t.strikes[:] = t.penalty[:] = t.let_by[:] = t.fuel[:] = t.aggression[:] = 0.0
    t.mate[:], f._holds[:], f.stewards._off[:] = -1, False, False
    for c in range(cars):
        put(f, c, 300.0 + 700.0 * c)
    return f


def put(f, c, s, lateral=None, speed=40.0):
    f.sim.place(c, s, f._line[np.searchsorted(f.sim.tracks[0].s, s)] if lateral is None else lateral, speed)
    f.sections.restart(c)
    f._broken[c], f._fuel[c], f._charge[c] = f.broken[c], f.sim.condition.state.fuel[c], f.charge()[c]


def test_contact_breaks_cars_and_the_driver_is_told():
    f = quiet()
    assert (told(f, "damage") == 0).all() and not f.broken.any()
    put(f, 0, 300.0, 0.0, 60.0), put(f, 1, 305.8, 0.0, 52.0)
    f.step(np.zeros((4, 4)))
    assert f.trouble.damage.nose[0] > 0.1 and f.trouble.damage.floor[1] > 0 and not f.broken[2:].any()
    assert told(f, "damage")[0, 0] > 0 and told(f, "damage")[1, 1] > 0
    f.attacks = False                                    # an exam
    for c in range(5):
        f.spawn(c)
    put(f, 0, 300.0, 0.0, 60.0), put(f, 1, 305.8, 0.0, 52.0)
    f.step(np.zeros((4, 4)))
    assert f.hits[0] and not f.broken.any()


def test_what_can_be_broken_at_the_start_is_seen_and_slows_the_rule_driver():
    f, rng = quiet(), np.random.default_rng(1)
    seen = {}
    for _ in range(200):
        put(f, 0, 300.0)
        what = damaged.draw(f.trouble, 0, rng)
        assert f.broken[0] > 0 and told(f, "damage")[0].any() and not f.trouble.broken_down[0]
        seen[what] = f.trouble.grip()[0]
    assert set(seen) == set(damaged.WHAT) and seen["front wing"] < 1 and seen["flat tyre"] < 0.9


def test_the_fourth_time_over_the_track_limits_costs_five_seconds():
    f = quiet()
    costs = []
    for _ in range(5):
        f.sim.off[0], f.stewards._struck[0] = True, 10.0
        costs.append(f.stewards.judge(np.zeros((1, 5, 5)), np.zeros(5, dtype=bool))[0])
        f.sim.off[0] = False
        f.stewards.judge(np.zeros((1, 5, 5)), np.zeros(5, dtype=bool))
    assert costs == pytest.approx([*STRIKE_COST, 5 * SECOND_COST, 5 * SECOND_COST])
    assert f.aware.told.strikes[0] == 5 and f.aware.told.penalty[0] == 10
    assert told(f, "penalties")[0, :2].tolist() == [1.25, 1.0]
    f.sim.off[1], blame = True, np.zeros((1, 5, 5))
    blame[0, 2, 1] = 1.0                                 # car 2 pushed it off
    assert f.stewards.judge(blame, np.array([False, True, False, False, False]))[1] == 0
    assert f.aware.told.strikes[1] == 0 and f.aware.told.penalty[2] == 10
    f.stewards.judge(blame, np.array([False, True, False, False, False]))
    assert f.aware.told.penalty[2] == 10                 # one contact is one penalty


def test_a_place_against_a_car_with_a_penalty_is_worth_little_and_both_see_it():
    f = quiet()
    put(f, 0, 300.0), put(f, 1, 330.0)
    f.aware.told.penalty[1] = 5.0
    won, given = f._worth()
    assert won[0, 0, 1] == given[0, 1, 0] == moments.FREE_PLACE and won[0, 0, 2] == 1
    assert told(f, "penalties")[0].tolist() == [0, 0, 0.5, 0]


def test_an_order_to_let_the_team_mate_by_is_shown_and_costs_who_ignores_it():
    f = quiet("day")
    f.mix.draw = lambda rng, alone: moments.FIRST + moments.NAMES.index("team order")
    f.begin()
    assert f.aware.told.mate.tolist() == [1, 0, 3, 2, -1] and f._lets_by.tolist() == [-1, 0, -1, 2, -1]
    f.sim.v[:], f.sim.s[0] = 50.0, f.sim.s[1] - 20.0
    costs = [f._for_yielding()[1] for _ in range(300)]
    assert f.aware.told.let_by[1] == 1 and costs[0] == 0 and costs[-1] == moments.HELD_UP_COST
    assert sum(cost == 0 for cost in costs) == pytest.approx(moments.ORDER_FREE_S / f.sim.dt, abs=2)
    assert told(f, "team-mate")[1, 1] == 1 and told(f, "team-mate")[0, 0] == 1


def test_who_has_to_stay_behind_his_team_mate_wins_nothing_by_passing_him():
    f = quiet()
    put(f, 0, 300.0), put(f, 1, 330.0)
    f._pair(0, 1)
    f._holds[:] = True
    f._for_yielding()
    assert f.aware.told.let_by[:2].tolist() == [-1, 0]
    won, given = f._worth()
    assert won[0, 0, 1] == given[0, 0, 1] == 0 and won[0, 0, 2] == 1
    assert f._for_mates(np.array([True, True, True, False, False])).tolist() == [MATE_HIT, MATE_HIT, 1, 1, 1]


def test_fuel_costs_only_who_is_short_of_it_and_charge_is_worth_something():
    f = quiet()
    f.aware.told.fuel[:2] = -1.0, 1.0
    state, calm = f.sim.condition.state, (np.zeros(5, dtype=bool), np.zeros(5))
    f._for_later(*calm)
    state.fuel[:2] -= 0.1
    assert f._for_later(*calm)[:3] == pytest.approx([-0.1 * FUEL_COST, 0, 0])
    state.charge[2] -= 0.1 * f._store[2]
    assert f._for_later(*calm)[2] == pytest.approx(-0.1 * CHARGE_WORTH)


def test_coming_back_onto_the_road_in_front_of_somebody_costs():
    f = quiet()
    put(f, 0, 300.0, 0.0, 15.0), put(f, 1, 270.0, 0.0, 60.0)
    assert not f._for_rejoining(f._gaps()).any()
    f._back_since[0] = 1.0
    assert f._for_rejoining(f._gaps())[0] > 0
    put(f, 1, 150.0, 0.0, 20.0)
    assert not f._for_rejoining(f._gaps()).any()


def test_one_move_to_defend_is_free_and_the_second_one_is_not():
    f = quiet()
    corners, moves = f.aware.corners, f.aware.moves
    here = next(s for s in np.arange(0, f._length[0], 10.0) if 250 < corners.to_brake[corners.at(np.array([s]))[0]] < 400 and corners.within[corners.at(np.array([s]))[0]] < 0)
    put(f, 0, here, None, 60.0)
    near, line = np.array([20.0, *[np.inf] * 4]), f.sim.lateral[0]

    def go(aside):
        f.sim.lateral[0] = line + aside
        return bool(moves.update(near)[0])
    assert not any(go(x) for x in (0, 0, 1, 2, 3, 3.5)) and moves.used[0] and told(f, "moves")[0, 0] == 1
    assert not any(go(x) for x in (2.5, 1, 0))           # back to the line
    assert any(go(x) for x in (-1, -2, -3))              # and out on the other side
    near[0] = np.inf
    assert not go(0) and not moves.used[0]
    put(f, 0, corners.start[corners.target[corners.at(f.sim.s[:1])[0]]] + 7.0, None, 60.0)
    near[0], line = 20.0, f.sim.lateral[0]
    go(0)
    assert go(2.5)                                       # under braking even the first one is wrong


def test_a_car_that_brakes_is_seen_late_and_one_that_goes_on_is_seen_right():
    f = quiet()
    sim, late = f.sim, round(REACTION_S / f.sim.dt)
    fast = lambda pedal: np.column_stack([np.zeros(5), np.full(5, pedal)])
    for _ in range(12):
        sim.step(fast(0.0))
        f.aware.reaction.note()
    x, y, _, v, _ = f.aware.reaction.seen()
    assert np.abs(v - sim.v).max() < 0.5 and np.hypot(x - sim.x, y - sim.y).max() < 0.8
    errors = []
    for _ in range(3 * late):
        sim.step(fast(-1.0))
        f.aware.reaction.note()
        errors.append(f.aware.reaction.seen()[3] - sim.v)
    errors = np.array(errors)
    assert (errors[late - 1] > 4).all() and np.abs(errors[-1]).max() < 2.5       # once it has braked for a while, everybody knows
    put(f, 0, 900.0, 0.0, 20.0)
    x, y, _, v, _ = f.aware.reaction.seen()
    assert v[0] == 20 and np.hypot(x[0] - sim.x[0], y[0] - sim.y[0]) < 1e-9


def test_a_flag_is_known_after_the_reaction_time():
    f = quiet("day")
    f.flags.show(0, f.sim.s[0] - 50.0)
    shown = []
    for _ in range(10):
        f.flags.update()
        shown.append(bool(f.flags.no_passing[0]))
    assert shown.index(True) == round(REACTION_S / f.sim.dt)


def test_the_new_drills_mean_something():
    exam = DrillExam(["Spielberg"], starts=24, extras=ALL, drills=("slipstream", "team order", "broken wing", "push or save", "lapping"))
    found = exam.measure()
    assert found["broken wing"]["done"] > 0.8 and found["push or save"]["done"] < 0.6        # the rules know no orders
    assert all(0 <= mark["done"] <= 1 and mark["metres"] > 300 for mark in found.values())
