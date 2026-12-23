"""Four wheels (sim/wheels.py): what differs between the left and the right side of the car."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, FORCE
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.wheels import FL, FR, RL, RR, WheelParams, Wheels


def lap(effects, seconds=75, wearing=True, track="Spielberg", plain=False):
    sim = BatchSim([track], 1, "f1-2025", plain=plain, wearing=wearing, effects=effects)
    if wearing:
        sim.fit(0, fuel=10, tyre_temp=95)
    sim.place(0, s=0.0)
    driver = ExpertDriver(sim, margin=0.93)
    for _ in range(int(seconds / sim.dt)):
        sim.step(driver.act())
        yield sim


def felt(wheels, sim):
    cond = np.tile(sim.cond[0], (sim.n_cars, 1))
    wheels.before(sim, cond, np.zeros((sim.n_cars, 2)))
    return cond


def turning(ay, plain=True, **kwargs):
    """One car in the middle of a steady corner, with its wheels effect."""
    wheels = Wheels(**kwargs)
    sim = BatchSim(["Spielberg"], 1, "f1-2025", plain=plain, effects=[wheels])
    sim.v[0] = 50.0
    sim.force[0, [FORCE["load_front"], FORCE["load_rear"], FORCE["ay"]]] = 7000.0, 9000.0, ay
    return wheels, sim


def test_an_equal_split_on_flat_asphalt_changes_nothing():
    plain = [(s.x[0], s.v[0]) for s in lap([], 20, wearing=False, plain=True)]
    wheels = [(s.x[0], s.v[0]) for s in lap([Wheels()], 20, wearing=False, plain=True)]
    np.testing.assert_allclose(wheels, plain, atol=1e-6)


def test_the_outer_wheels_carry_the_car_in_a_corner():
    wheels, sim = turning(ay=25.0)  # to the left
    felt(wheels, sim)
    load = wheels.load[0]
    assert load[FR] > load[FL] and load[RR] > load[RL]
    np.testing.assert_allclose([load[FL] + load[FR], load[RL] + load[RR]], [7000.0, 9000.0])
    moment = (load[FR] - load[FL] + load[RR] - load[RL]) / 2 * sim.car.track_width
    assert moment == pytest.approx(sim.car.mass * 25.0 * sim.car.cg_height)


def test_a_stiffer_front_moves_grip_from_the_front_to_the_rear_axle():
    wheels, sim = turning(ay=25.0)
    wheels.fit(0, roll_front=0.62)
    cond = felt(wheels, sim)
    assert cond[0, COND["grip_front"]] < 1 < cond[0, COND["grip_rear"]]


def test_grass_under_the_loaded_wheels_costs_more_than_under_the_light_ones():
    def grip(lateral_side, ay=25.0):
        wheels, sim = turning(ay, plain=False)
        sim.lateral[0] = sim.left[0] if lateral_side == "left" else -sim.right[0]
        return felt(wheels, sim)[0, COND["grip_front"]]
    assert grip("right") < 1 < grip("left")  # turning left: the right wheels are loaded


def test_a_kerb_under_one_wheel_hits_that_wheel_and_the_hit_fades():
    wheels, sim = turning(ay=0.0, plain=False)
    station = int(np.flatnonzero(sim._kerb[0])[30])
    sim.near[0] = station
    sim.heading[0] = sim._theta[0, station]
    sim.left[0], sim.right[0] = 6.0, 6.0
    sim.lateral[0] = 6.0 - 0.8 + 0.6  # only the left wheels are over the line
    felt(wheels, sim)
    first = wheels.strike[0].copy()
    for _ in range(20):
        felt(wheels, sim)
    assert first[FL] > 500 and first[FR] == 0
    assert wheels.strike[0, FL] < 0.1 * first[FL]


def test_the_outer_tyres_get_hotter_and_wear_more_but_the_axle_stays_the_same():
    wheels = Wheels()
    for sim in lap([wheels], track="Catalunya"):
        pass
    state = sim.condition.state
    wear, surface = wheels.wear[0], wheels.surface[0]
    np.testing.assert_allclose([wear[:2].mean(), wear[2:].mean()], [state.wear_front[0], state.wear_rear[0]])
    np.testing.assert_allclose([surface[:2].mean(), surface[2:].mean()], [state.surface_front[0], state.surface_rear[0]])
    assert wear[FL] > 1.2 * wear[FR]  # Barcelona is known for wearing out the front left
    assert np.ptp(surface[:2]) < 80


def test_new_tyres_start_equal():
    wheels = Wheels()
    for sim in lap([wheels], 30):
        pass
    sim.condition.pit_stop(0, 2)
    felt(wheels, sim)
    assert np.ptp(wheels.wear[0]) == 0 and np.ptp(wheels.surface[0]) == 0


@pytest.mark.parametrize("bad", [{"roll_front": 0.2}, {"roll_front": np.nan}, {"kerb_stiff": -1.0}, {"settle_s": 0.0}])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        WheelParams(**bad)


def test_with_worn_tyres_an_equal_split_still_gives_the_grip_of_the_axle():
    wheels = Wheels()
    for sim in lap([wheels], 40):
        pass
    sim.force[:] = 0.0
    sim.force[0, [FORCE["load_front"], FORCE["load_rear"]]] = 7000.0, 9000.0  # straight on, no kerb
    wheels._equal(0)
    wheels._wear_then[0], wheels.strike[:], wheels._followed[:], wheels._rise[:] = 0.0, 0.0, 0.0, 0.0
    np.testing.assert_allclose(wheels._tyres(sim), 1.0)


def test_cars_do_not_share_what_their_wheels_went_through():
    wheels = Wheels()
    sim = BatchSim(["Spielberg"], 2, "f1-2025", wearing=True, effects=[wheels])
    sim.place(1, s=1000.0)
    sim.held[1] = True
    driver = ExpertDriver(sim, margin=0.93)
    for _ in range(int(40 / sim.dt)):
        sim.step(driver.act())
    assert np.ptp(wheels.wear[0]) > 0 and np.ptp(wheels.wear[1]) == 0 and np.ptp(wheels.surface[1]) == 0
    sim.place(0, s=0.0)
    assert np.ptp(wheels.wear[0]) == 0 and not wheels.worst[0].any()


def test_cars_with_neutral_conditions_stay_neutral():
    from dataclasses import replace
    wheels = Wheels()
    sim = BatchSim(["Spielberg"], 1, "f1-2025", plain=True, wearing=True, effects=[wheels])
    sim.condition.set_params(0, replace(sim.condition.car_params[0], neutral=True))
    sim.force[0, [FORCE["load_front"], FORCE["load_rear"], FORCE["ay"], FORCE["friction_front_w"]]] = 7000.0, 9000.0, 25.0, 1e5
    felt(wheels, sim)
    for _ in range(100):
        wheels.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    np.testing.assert_allclose(wheels._tyres(sim), 1.0)


def test_split_mu_braking_yaws_toward_higher_grip_and_accelerating_toward_lower_grip():
    def yaw_for(lateral, force_col, watts, split_yaw=True):
        wheels = Wheels(WheelParams(split_yaw=split_yaw))
        sim = BatchSim(["Spielberg"], 1, "f1-2025", plain=False, effects=[wheels])
        sim.v[0] = 50.0
        sim.left[0], sim.right[0] = 6.0, 6.0
        sim.lateral[0] = lateral
        sim.force[0, [FORCE["load_front"], FORCE["load_rear"]]] = 7000.0, 9000.0
        sim.force[0, force_col] = watts
        return felt(wheels, sim)[0, COND["yaw_push"]]

    assert yaw_for(0.0, FORCE["brake_front_w"], 5e5) == 0.0
    assert yaw_for(-6.5, FORCE["brake_front_w"], 5e5, split_yaw=False) == 0.0
    assert yaw_for(-6.5, FORCE["brake_front_w"], 5e5) > 1000.0  # right on grass: braking pulls left
    assert yaw_for(-6.5, FORCE["engine_w"], 6.2e5) < -500.0     # right on grass: throttle pulls right
    assert yaw_for(-6.5, FORCE["brake_front_w"], 1e5) == 0.0    # a light touch: neither tyre slides, so both brake alike


def test_all_effects_keeps_split_yaw_and_dirty_air_heating_off_by_default():
    from f1sim.sim.cooling import Cooling
    from f1sim.sim.full import all_effects

    default_effects = all_effects(corrected=True)
    default_wheels = next(e for e in default_effects if isinstance(e, Wheels))
    default_cooling = next(e for e in default_effects if isinstance(e, Cooling))
    assert default_wheels.params.split_yaw is False
    assert default_cooling.params.dirty_air_temp == 0.0

    enabled_effects = all_effects(corrected=True, split_yaw=True, dirty_air_heating=True)
    enabled_wheels = next(e for e in enabled_effects if isinstance(e, Wheels))
    enabled_cooling = next(e for e in enabled_effects if isinstance(e, Cooling))
    assert enabled_wheels.params.split_yaw is True
    assert enabled_cooling.params.dirty_air_temp == 35.0
