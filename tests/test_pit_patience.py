"""Traffic may put off a stop for a few laps. It does not keep a car out on worn tyres for the rest of the race."""
from f1sim.car.condition_params import MEDIUM
from f1sim.race.full_race import full_race
from f1sim.race.rejoin import WAIT_LAPS
from f1sim.race.strategy import Situation, decide

FREE = 23.9
AFTER = (42.4, 29.5, 30.0, FREE)     # s of a stop one lap later and so on: clear in four laps, and so it said on every lap [M]


def laps_until_the_stop(now_s, later, first=26, laps=71):
    """Laps from `first` on until a car in Sao Paulo that sees the same traffic every lap is called in, None for never."""
    race = full_race("SaoPaulo", 2, laps)
    wall, model = race.pits.wall, race.pits.model
    wall._free[0] = FREE, FREE
    for age in range(first, laps - 5):
        now = Situation(MEDIUM, age, laps - age, now_s, pit_loss_later=later)
        if wall.patience(0, now, decide(now, model), model).pit:
            return age - first
    return None


def test_a_car_does_not_wait_for_ever_for_a_gap_that_does_not_come():
    waited = laps_until_the_stop(53.9, AFTER)
    assert waited is not None and waited <= WAIT_LAPS


def test_a_short_wait_for_a_gap_is_still_allowed():
    assert laps_until_the_stop(53.9, AFTER) > 1


def test_without_traffic_nothing_changes():
    race = full_race("SaoPaulo", 2, 71)
    wall, model = race.pits.wall, race.pits.model
    wall._free[0] = FREE, FREE
    for age in range(1, 66):
        now = Situation(MEDIUM, age, 71 - age, FREE)
        call = decide(now, model)
        assert wall.patience(0, now, call, model) == call
