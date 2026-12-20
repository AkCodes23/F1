"""Race control: flags, virtual and full safety car, restart, penalties."""
import numpy as np
import pytest

from f1sim.race.control import (GREEN, RESTART, SAFETY_CAR, SC_ENDING, VSC, VSC_ENDING, ControlParams, ObedientDrivers,
                                RaceControl)
from f1sim.race.drivers import RaceDrivers
from f1sim.race.penalties import DRIVE_THROUGH, FIVE, TEN
from f1sim.race.race import Race
from f1sim.sim.telemetry import Telemetry

QUEUE_M = 56.0  # ten car lengths of 5.6 m
QUICK = ControlParams(recover_sc_s=15.0, recover_vsc_s=10.0)


def field(distances, speed=50.0, track="Spielberg", laps=10, params=QUICK, **options):
    """Cars at these race distances on the middle of the road, with race control."""
    race = Race(track, cars=len(distances), laps=laps, **options)
    for c, d in enumerate(distances):
        race.place(c, d, 0.0, speed)
    return race, RaceControl(race, params)


def wreck(race, c, beyond=None):
    """Car c stands still and is out, on the road or with its middle `beyond` metres outside the white line."""
    lateral = 0.0 if beyond is None else float(race.sim.left[c]) + beyond
    race.place(c, float(race.distance[c]), lateral, 0.0)
    race.out[c] = True


def run(race, control, drivers, until, limit_s=600.0):
    """Drive until the condition holds. Returns False if it did not within the time limit."""
    end = race.t + limit_s
    while race.t < end:
        if until():
            return True
        race.step(drivers.act())
        control.update()
    return False


def coast(race, control, seconds):
    for _ in range(round(seconds / race.sim.dt)):
        race.step(np.zeros((race.sim.n_cars, 2)))
        control.update()


def drive(race, control, seconds):
    end, drivers = race.t + seconds, ObedientDrivers(race, control, pace=np.full(race.sim.n_cars, 0.95))
    run(race, control, drivers, lambda: race.t >= end - 1e-6)


def reasons(control, c):
    return [entry.reason for entry in control.log if entry.car == c]


# --- no incident ---------------------------------------------------------------------------------------------------

def test_without_an_incident_there_are_no_flags_and_the_race_is_bit_identical():
    plain, watched = (Race("Spielberg", cars=8, laps=3, seed=1) for _ in range(2))
    control = RaceControl(watched)
    free, obedient = RaceDrivers(plain), ObedientDrivers(watched, control)
    flagged = False
    for _ in range(20 * 100):
        plain.step(free.act())
        watched.step(obedient.act())
        control.update()
        flagged |= bool(control.flags.any()) or control.state != GREEN
    assert not flagged and np.isinf(control.speed_limit).all() and not control.no_passing.any()
    for name in ("x", "y", "v", "vy", "heading", "yaw_rate", "travelled"):
        assert np.array_equal(getattr(plain.sim, name), getattr(watched.sim, name)), name
    assert np.array_equal(plain.eligible, watched.eligible)


# --- flags and which safety car ------------------------------------------------------------------------------------

@pytest.mark.parametrize("beyond, flag, state", [(None, 2, SAFETY_CAR), (2.0, 2, SAFETY_CAR), (8.0, 2, VSC), (25.0, 1, GREEN)])
def test_where_a_car_stands_decides_the_flag_and_the_safety_car(beyond, flag, state):
    race, control = field([1000.0, 3000.0])
    wreck(race, 1, beyond)
    drive(race, control, 5.0)
    sector = int(3000.0 / race.sim.tracks[0].length * 20)
    assert control.flags[sector] == flag and control.state == state
    assert control.flags[(sector + 5) % 20] == 0


def test_the_flag_is_out_before_the_safety_car_and_green_again_when_the_car_drives_on():
    race, control = field([1000.0, 3000.0])
    race.sim.v[1] = 1.0
    control._moved[:] = True
    coast(race, control, 1.5)
    shown = control.flags.max()
    race.sim.v[1] = 30.0
    coast(race, control, 0.2)
    assert shown == 2 and control.flags.max() == 0 and control.state == GREEN


def test_an_incident_stays_flagged_until_the_marshals_are_done_even_after_the_car_is_gone():
    race, control = field([1000.0, 3000.0], params=ControlParams(recover_sc_s=30.0))
    wreck(race, 1)
    drive(race, control, 15.0)
    assert race.cleared[1] and control.flags.max() == 2 and control.state == SAFETY_CAR


def test_a_car_about_to_be_lapped_is_shown_blue_flags():
    lap = Race("Spielberg", cars=1).sim.tracks[0].length
    race, control = field([2 * lap + 1000.0, lap + 1030.0, 2 * lap + 970.0])
    drive(race, control, 0.1)
    assert control.blue.tolist() == [False, True, False]


# --- safety car ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def safety_car_race():
    """Five spread cars and a wreck. Records one safety car period up to ten seconds after the green flag."""
    race, control = field([5300.0, 5100.0, 4900.0, 4700.0, 4500.0, 7000.0])
    wreck(race, 5)
    drivers = ObedientDrivers(race, control, pace=np.array([0.93, 0.95, 0.96, 0.98, 1.0, 0.96]))
    history = []
    green = []

    def record():
        if control.state == GREEN and history and history[-1]["state"] != GREEN or green:
            green.append(race.t)
        history.append({"state": control.state, "order": race.order.position.copy(), "d": race.distance.copy(),
                        "v": race.sim.v.copy(), "no_passing": control.no_passing.copy(), "eligible": race.eligible.any(),
                        "drs": race.sim.drs[:5].any(), "sc": control.safety_car_s, "t": race.t})
        return len(green) > 200

    finished = run(race, control, drivers, record, 900.0)
    return race, control, history, finished


def test_the_safety_car_goes_through_its_stages_in_order(safety_car_race):
    _, _, history, finished = safety_car_race
    states = [h["state"] for h in history]
    changes = [s for i, s in enumerate(states) if i == 0 or s != states[i - 1]]
    assert finished and changes == [GREEN, SAFETY_CAR, SC_ENDING, RESTART, GREEN]


def test_the_field_bunches_up_behind_the_safety_car(safety_car_race):
    _, _, history, _ = safety_car_race
    last = [h for h in history if h["state"] == SC_ENDING][-1]
    gaps = -np.diff(last["d"][:5])
    assert (gaps > 5.6).all() and (gaps <= 1.1 * QUEUE_M).all(), gaps  # having joined, the last one may still be closing up


def test_nobody_gains_a_place_or_a_penalty_under_the_safety_car(safety_car_race):
    _, control, history, _ = safety_car_race
    under = [h["order"][:5] for h in history if h["state"] in (SAFETY_CAR, SC_ENDING, RESTART)]
    assert all(np.array_equal(order, [1, 2, 3, 4, 5]) for order in under)
    assert not control.time_penalty.any(), control.log


def test_drs_is_off_until_everyone_has_crossed_the_line_after_the_restart(safety_car_race):
    _, _, history, _ = safety_car_race
    under = [h for h in history if h["state"] != GREEN]
    assert not any(h["eligible"] or h["drs"] for h in under[1:])


def test_passing_is_free_for_each_car_from_its_own_crossing_of_the_line(safety_car_race):
    race, _, history, _ = safety_car_race
    lap = race.sim.tracks[0].length
    restart = [h for h in history if h["state"] == RESTART]
    start = np.floor(restart[0]["d"][:5] / lap)
    for h in restart[1:]:
        assert np.array_equal(h["no_passing"][:5], np.floor(h["d"][:5] / lap) == start)


def test_the_field_races_again_after_the_restart(safety_car_race):
    _, _, history, _ = safety_car_race
    slow = np.mean([h["v"][0] for h in history if h["state"] == SC_ENDING])
    assert np.isnan(history[-1]["sc"]) and np.mean([h["v"][0] for h in history[-200:]]) > 1.3 * slow


def test_lapped_cars_may_pass_the_safety_car_and_get_their_lap_back():
    lap = Race("Spielberg", cars=1).sim.tracks[0].length
    race, control = field([2 * lap + 1000.0, lap + 940.0, 2 * lap + 880.0, 2 * lap + 3000.0], laps=20)
    wreck(race, 3)
    drivers = ObedientDrivers(race, control, pace=np.full(4, 0.96))
    before = race.distance[0] - race.distance[1]
    restarted = run(race, control, drivers, lambda: control.state == RESTART, 900.0)
    assert restarted and before > lap
    assert race.distance[0] - race.distance[1] < lap
    assert race.order.position[:3].tolist() == [1, 3, 2] and not control.time_penalty.any(), control.log
    assert any("LAPPED CARS" in text for _, text in control.messages)


def test_the_safety_car_goes_in_before_the_flag_and_nobody_passes_before_the_line():
    lap = Race("Spielberg", cars=1).sim.tracks[0].length
    race, control = field([lap + 600.0, lap + 500.0, lap + 1500.0], laps=2, params=ControlParams(recover_sc_s=300.0))
    wreck(race, 2)
    drivers = ObedientDrivers(race, control, pace=np.array([0.93, 1.0, 0.96]))
    assert run(race, control, drivers, lambda: race.finished, 400.0)
    assert race.result()[:2] == [0, 1] and not control.time_penalty.any()


# --- virtual safety car --------------------------------------------------------------------------------------------

def test_under_the_virtual_safety_car_everyone_slows_down_and_keeps_the_gaps():
    race, control = field([5300.0, 5100.0, 4900.0, 7000.0], params=ControlParams(recover_vsc_s=40.0))
    wreck(race, 3, beyond=8.0)
    drivers = ObedientDrivers(race, control, pace=np.array([0.94, 0.96, 0.98, 0.96]))
    assert run(race, control, drivers, lambda: control.state == VSC, 10.0)
    began = race.t
    run(race, control, drivers, lambda: race.t > began + 5)
    gap = race.order.gap_leader_s[2]
    run(race, control, drivers, lambda: race.t > began + 35)
    moving = race.sim.v[:3] <= control.speed_limit[:3] * 1.03
    assert control.state == VSC and moving.all()
    assert race.order.position[:3].tolist() == [1, 2, 3] and race.order.gap_leader_s[2] > 0.5 * gap
    assert run(race, control, drivers, lambda: control.state == VSC_ENDING, 30.0)
    ending = race.t
    assert run(race, control, drivers, lambda: control.state == GREEN, 30.0)
    assert 10.0 <= race.t - ending <= 15.1
    assert not control.time_penalty.any(), control.log


def test_ignoring_the_virtual_safety_car_costs_a_penalty():
    race, control = field([5300.0, 7000.0], params=ControlParams(recover_vsc_s=40.0))
    wreck(race, 1, beyond=8.0)
    drivers = RaceDrivers(race, pace=np.full(2, 0.96))
    run(race, control, drivers, lambda: control.state == VSC_ENDING)
    run(race, control, drivers, lambda: control.state == GREEN)
    assert control.log[-1].penalty == DRIVE_THROUGH and control.time_penalty[0] == 20.0


# --- yellow flags --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("obedient", [True, False])
def test_not_slowing_for_a_yellow_flag_is_punished(obedient):
    race, control = field([4316.0 + 300.0, 4316.0 + 2600.0], params=ControlParams())
    wreck(race, 1, beyond=25.0)
    race._out_for[1] = -60.0  # the marshals take longer
    pace = np.full(2, 0.97)
    drivers = ObedientDrivers(race, control, pace=pace) if obedient else RaceDrivers(race, pace=pace)
    run(race, control, drivers, lambda: race.distance[0] > 4316.0 + 3300.0, 120.0)
    assert control.state == GREEN
    assert (control.time_penalty[0] == 0) == obedient, control.log


def test_the_shorter_way_round_the_inside_of_a_bend_is_not_speeding():
    race, control = field([3440.0, 4200.0], track="Silverstone", params=ControlParams())
    wreck(race, 1, beyond=2.0)
    race._out_for[1] = -60.0
    control._send_safety_car = lambda now: None  # only the local flags
    run(race, control, ObedientDrivers(race, control, pace=np.full(2, 0.96)), lambda: race.distance[0] > 4740.0, 120.0)
    assert control.state == GREEN and not control.time_penalty.any(), control.log


# --- passing -------------------------------------------------------------------------------------------------------

def swap(race, control, a, b):
    """Car a, close behind b, is suddenly close ahead of it."""
    d = float(race.distance[b])
    race.place(a, d - 15.0, 0.0, 40.0)
    control.update()
    race.place(a, d + 15.0, 0.0, 40.0)
    control.update()


def under_safety_car():
    race, control = field([2000.0, 1960.0, 1800.0, 3000.0], speed=40.0, params=ControlParams(recover_sc_s=300.0))
    wreck(race, 3)
    drivers = ObedientDrivers(race, control, pace=np.full(4, 0.96))
    run(race, control, drivers, lambda: control.state == SAFETY_CAR and race.t > 10.0)
    return race, control, drivers


def test_passing_under_the_safety_car_costs_ten_seconds():
    race, control, drivers = under_safety_car()
    swap(race, control, 1, 0)
    end = race.t + 12.0
    run(race, control, drivers, lambda: race.t > end)
    assert control.time_penalty.tolist() == [0, 10, 0, 0] and "passing" in reasons(control, 1)[0]


def test_a_car_that_slows_with_an_obvious_problem_may_be_passed():
    race, control, drivers = under_safety_car()
    d = float(race.distance[0])
    race.place(1, d - 15.0, 0.0, 40.0)
    control.update()
    race.place(1, d + 15.0, 0.0, 40.0)
    race.sim.v[0] = 12.0
    control.update()
    end = race.t + 12.0
    run(race, control, drivers, lambda: race.t > end)
    assert not control.time_penalty.any(), control.log


def test_giving_the_place_back_avoids_the_penalty():
    race, control, drivers = under_safety_car()
    swap(race, control, 1, 0)
    swap(race, control, 0, 1)
    end = race.t + 12.0
    run(race, control, drivers, lambda: race.t > end)
    assert not control.time_penalty.any(), control.log


# --- collisions and track limits -----------------------------------------------------------------------------------

def test_running_into_the_car_ahead_is_punished_when_it_costs_that_car_a_place():
    lap = 4316.0
    race, control = field([lap + 700.0, lap + 694.8, lap + 600.0], params=ControlParams())
    race.sim.v[1] = 60.0
    for _ in range(5):
        race.step(np.zeros((3, 2)))
        control.update()
    assert race.hits[:2].all()
    race.place(0, lap + 400.0, 0.0, 30.0)  # the car that was hit falls back
    drive(race, control, 6.0)
    assert control.time_penalty[1] == 10.0 and any("collision" in r for r in reasons(control, 1))
    assert control.time_penalty[0] == 0.0


def test_a_touch_without_consequence_is_not_punished():
    lap = 4316.0
    race, control = field([lap + 700.0, lap + 694.8, lap + 300.0], params=ControlParams())
    race.sim.v[1] = 52.0
    drive(race, control, 7.0)
    assert race.hits[:2].all() and control.time_penalty[1] == 0.0


def leave_the_track(race, control, c, times):
    for _ in range(times):
        for off in (True, False):
            race.sim.off[c] = off
            race.t += 5.0
            control.update()


def test_track_limits_are_warned_about_before_they_cost_five_seconds():
    race, control = field([1000.0, 500.0])
    leave_the_track(race, control, 0, 3)
    warned = control.warnings[0], control.time_penalty[0]
    leave_the_track(race, control, 0, 2)
    assert warned == (3, 0.0) and "black and white" in reasons(control, 0)[2]
    assert control.time_penalty.tolist() == [10.0, 0.0] and control.warnings[1] == 0


# --- serving, and the result ---------------------------------------------------------------------------------------

def pit_lane_visit(give=None, call=True):
    """One car on its way to the pits. Returns the seconds in the lane, the race and race control."""
    race, control = field([3100.0, 100.0], wearing=True, pits=True, laps=30)
    race.pits._strategist = lambda situation, model: type("Call", (), {"pit": False})()
    if give:
        control.give(0, give, "test")
    if call:
        race.pits.calls[0] = 2
    drivers = ObedientDrivers(race, control, pace=np.full(2, 0.95))
    assert run(race, control, drivers, lambda: race.pits.inside[0], 60.0)
    entered = race.t
    assert run(race, control, drivers, lambda: not race.pits.inside[0], 80.0)
    return race.t - entered, race, control


@pytest.mark.parametrize("kind, seconds", [(FIVE, 5.0), (TEN, 10.0)])
def test_a_time_penalty_is_served_standing_at_the_next_stop(kind, seconds):
    normal, _, _ = pit_lane_visit()
    longer, race, control = pit_lane_visit(kind)
    assert longer - normal == pytest.approx(seconds, abs=0.11)
    assert race.pits.stops[0] == 1 and control.time_penalty[0] == 0.0


def test_a_penalty_given_in_the_pit_lane_waits_for_the_next_stop():
    race, control = field([3100.0, 100.0], wearing=True, pits=True, laps=30)
    race.pits._strategist = lambda situation, model: type("Call", (), {"pit": False})()
    race.pits.calls[0] = 2
    drivers = ObedientDrivers(race, control, pace=np.full(2, 0.95))
    assert run(race, control, drivers, lambda: race.pits.inside[0], 60.0)
    run(race, control, drivers, lambda: race.t > 0 and race.pits._d[0] > 50.0, 10.0)
    control.give(0, FIVE, "test")
    assert run(race, control, drivers, lambda: not race.pits.inside[0], 80.0)
    assert race.pits.stops[0] == 1 and control.time_penalty[0] == 5.0


def test_a_drive_through_is_driven_without_stopping():
    normal, _, _ = pit_lane_visit()
    through, race, control = pit_lane_visit(DRIVE_THROUGH, call=False)
    assert through < normal - 2.5 and race.pits.stops[0] == 0 and control.time_penalty[0] == 0.0


def test_a_drive_through_waits_while_the_safety_car_is_out():
    race, control = field([1500.0, 1400.0, 1900.0], wearing=True, pits=True, laps=30)
    control.give(0, DRIVE_THROUGH, "test")
    drivers = ObedientDrivers(race, control, pace=np.full(3, 0.95))
    run(race, control, drivers, lambda: race.t > 0.2)
    called = race.pits.calls[0] >= 0
    wreck(race, 2)
    assert run(race, control, drivers, lambda: control.state == SAFETY_CAR, 10.0)
    assert called and race.pits.calls[0] < 0 and control.time_penalty[0] == 20.0


def test_a_stranded_car_may_always_be_passed():
    race, control = field([1500.0, 1400.0])
    race._standing[0] = 2.0  # the race counts it as stranded before control has seen it stand
    assert race.stranded[0]
    control.update()
    assert control.passable.tolist() == [True, False]


def test_a_drive_through_in_the_last_laps_becomes_twenty_seconds():
    race, control = field([3100.0, 100.0], wearing=True, pits=True, laps=3)
    control.give(0, DRIVE_THROUGH, "test")
    drive(race, control, 0.5)
    assert race.pits.calls[0] < 0 and control.time_penalty[0] == 20.0


def test_the_result_counts_the_penalties():
    race, control = field([100.0, 200.0, 300.0, 400.0])
    race.finish_time[:3], race.flag_laps[:3] = (100.0, 104.0, 99.0), (10, 10, 9)
    control.give(0, FIVE, "test")
    assert race.result() == [0, 1, 2, 3] and control.classification() == [1, 0, 2, 3]
    assert control.finish_time[0] == 105.0 and control.log[0][:3] == (race.t, 0, "test")


def test_an_unknown_penalty_is_refused():
    _, control = field([100.0])
    with pytest.raises(ValueError):
        control.give(0, "grid drop", "test")


# --- the rest ------------------------------------------------------------------------------------------------------

def test_the_same_race_gives_the_same_result():
    def once():
        race, control = field([1600.0, 1500.0, 1400.0, 2500.0])
        wreck(race, 3)
        run(race, control, ObedientDrivers(race, control), lambda: race.t > 60.0)
        return race.sim.x.copy(), race.sim.v.copy(), control.safety_car_s, tuple(control.log), tuple(control.messages)

    one, two = once(), once()
    assert np.array_equal(one[0], two[0]) and np.array_equal(one[1], two[1]) and one[2:] == two[2:]


def test_telemetry_has_flags_safety_car_and_penalties():
    race, control = field([1000.0, 3000.0])
    telemetry = Telemetry(race.sim, extra=control.channels())
    wreck(race, 1)
    control.give(0, FIVE, "test")
    drive(race, control, 5.0)
    telemetry.record()
    now = telemetry.latest(0)
    assert now["race_control"] == SAFETY_CAR and now["penalty"] == 5.0 and now["flag"] == 0
    assert telemetry.latest(1)["flag"] == 2


@pytest.mark.parametrize("wrong", [{"sectors": 0}, {"vsc_share": 1.2}, {"vsc_ending_s": 20.0}, {"near_m": np.nan},
                                   {"recover_sc_s": -1.0}])
def test_impossible_parameters_are_refused(wrong):
    with pytest.raises(ValueError):
        ControlParams(**wrong)
