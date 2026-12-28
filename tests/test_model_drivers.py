"""Trained models in a race: they drive alone, the rules help in traffic, and what each did is counted."""
import numpy as np
import pytest

from f1sim.race.control import RaceControl
from f1sim.race.models import ModelDrivers
from f1sim.race.race import Race


def drivers(*policies, laps=3, **options):
    race = Race("Spielberg", len(policies), laps, wearing=True, pits=True, **options)
    return race, ModelDrivers(race, RaceControl(race), list(policies))


def steady(action):
    """A stand-in for a trained model that always does the same and remembers what it was shown."""
    def act(obs):
        act.seen.append(obs.copy())
        return np.tile(np.array(action, dtype=np.float32), (len(obs), 1))
    act.seen = []
    return act


def spread(race, gap=1000.0):
    for c in range(race.sim.n_cars):
        race.place(c, 200.0 + gap * c, 0.0, speed=50.0)


def test_a_car_alone_on_the_road_is_driven_by_its_model():
    race, field = drivers(steady((0.0, 0.25)), None)
    spread(race)
    actions = field.act()
    assert actions[0] == pytest.approx([0.0, 0.25])
    assert not field.helped[0]
    assert not field.helped[1]  # it has no model, so nobody helps it


def test_the_rules_drive_close_behind_another_car_and_hand_back_afterwards():
    race, field = drivers(steady((0.0, 1.0)), None)
    race.place(1, 220.0, 0.0, speed=50.0)
    race.place(0, 200.0, 0.0, speed=50.0)
    assert field.act()[0, 1] < 1.0 and field.helped[0]
    race.place(1, 2200.0, 0.0, speed=50.0)
    for _ in range(int(3 / race.sim.dt)):
        race.place(0, 200.0, 0.0, speed=50.0)
        field.act()
    assert not field.helped[0]


def test_a_model_is_shown_a_higher_speed_when_there_is_less_grip():
    act = steady((0.0, 0.0))
    race, field = drivers(act, None)
    spread(race)
    field._feel = lambda: field.felt
    field.act()
    sure = act.seen[-1][0, 0]
    field.felt[:] = 0.7
    field.act()
    assert act.seen[-1][0, 0] == pytest.approx(sure * np.sqrt(field.told_grip(1.0) / field.told_grip(0.7)), rel=0.02)
    assert act.seen[-1][0, 0] > sure


def test_a_car_leaving_the_road_gets_help():
    race, field = drivers(steady((1.0, 1.0)), None)
    spread(race)
    edge = race.sim.left[0]
    race.place(0, 200.0, edge + 4.0, speed=50.0)
    field.act()
    assert field.helped[0]


def test_a_car_a_little_over_the_line_is_left_to_its_model():
    race, field = drivers(steady((0.0, 1.0)), None)
    spread(race)
    race.place(0, 200.0, race.sim.left[0] + 1.0, speed=50.0)
    field.act()
    assert not field.helped[0]


def test_the_wheel_changes_hands_on_a_straight_only():
    race, field = drivers(steady((0.0, 0.0)), None)
    bend = field.expert._bend[0]
    corner = field.expert.plans[0].line.station_s[np.abs(bend[: field.expert._n[0]]).argmax()]
    for at, expected in ((corner, False), (200.0, True)):
        race.place(0, at, 0.0, speed=40.0)
        race.place(1, at + 25.0, 0.0, speed=40.0)
        field.helped[:] = False
        field.act()
        assert field.helped[0] == expected


def test_the_share_of_help_is_counted():
    race, field = drivers(steady((0.0, 0.0)), None)
    spread(race)
    field.act()
    assert field.share_helped()[0] == 0.0
    race.place(1, 215.0, 0.0, speed=50.0)
    field.act()
    assert field.share_helped()[0] == pytest.approx(0.5)


def test_every_car_needs_an_entry():
    race = Race("Spielberg", 2, 1, wearing=True)
    with pytest.raises(ValueError):
        ModelDrivers(race, RaceControl(race), [None])


def test_a_model_that_trained_in_races_sees_the_others_and_drives_in_traffic_itself():
    from f1sim.race.sights import sight_size
    act = steady((0.0, 0.5))
    act.racing = True
    race, field = drivers(act, None)
    race.place(1, 220.0, 0.0, speed=50.0)
    race.place(0, 200.0, 0.0, speed=50.0)
    actions = field.act()
    assert not field.helped[0] and actions[0] == pytest.approx([0.0, 0.5])
    assert act.seen[-1].shape == (1, sight_size(race.sim.car))
    race.place(0, 200.0, race.sim.left[0] + 8.0, speed=50.0)  # far off the road it gets help like everybody
    field.act()
    assert field.helped[0]


def test_a_model_that_knows_flags_keeps_the_wheel_under_a_yellow_one():
    act = steady((0.0, 0.5))
    act.racing, act.extras = True, ("flags",)
    race, field = drivers(act, None)
    race.place(0, 200.0, 0.0, speed=30.0)
    race.place(1, 1500.0, 0.0, speed=30.0)
    field.control.flags[:] = 1
    field.control._instruct()
    field.act()
    assert not field.helped[0] and act.seen[-1][0, -1] == 1.0 and act.seen[-1][0, -3] < 5


def test_a_model_that_knows_its_race_is_told_about_it():
    from f1sim.race.awareness import SIZE
    from f1sim.race.saving import Saving
    act = steady((0.0, 0.2))
    act.racing, act.extras = True, ("aware",)
    race = Race("Spielberg", 3, 5, "f1-2025-calibrated", wearing=True, pits=True)
    field = ModelDrivers(race, RaceControl(race), [act, act, None], saving=Saving(race))
    for c, s in enumerate((900.0, 700.0, 500.0)):
        race.place(c, 4318.0 + s, 0.0, speed=50.0)
    race.pits.calls[1] = 1
    field.saving.set(1, tyres=0.5)
    for _ in range(5):
        race.step(field.act())
    told = field._cockpit.awareness.told
    assert told.position.tolist() == [1, 2, 3] and told.laps_left.tolist() == [4, 4, 4]
    assert told.push.tolist() == [0, -0.5, 0] and told.stop.tolist() == [0, 1, 0] and told.must_stop.all()
    assert act.seen[-1].shape[1] > SIZE and np.isfinite(act.seen[-1]).all()


def test_the_fuel_to_spare_is_what_the_last_kilometres_say():
    act = steady((0.0, 0.2))
    act.racing, act.extras = True, ("aware",)
    race = Race("Spielberg", 1, 10, "f1-2025-calibrated", wearing=True, fuel=20.0)
    field = ModelDrivers(race, RaceControl(race), [act])
    lap = race.sim.tracks[0].length
    race.place(0, 5 * lap, 0.0, speed=50.0)
    start = field._briefing._from[0]
    burnt = 10.0
    race.sim.condition.state.fuel[0] = 20.0 - burnt
    field.act()
    needed = burnt / (5 * lap - start) * 5 * lap
    assert field._cockpit.awareness.told.fuel[0] == pytest.approx(np.clip((9.5 - needed) / (0.05 * needed), -1, 1), abs=1e-6)
