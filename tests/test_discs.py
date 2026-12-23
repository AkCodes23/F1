"""Four brake discs that share an axle's heat (sim/discs.py, sim/brake_use.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.discs import DiscParams, Discs
from f1sim.sim.dynamics import COND, FORCE
from f1sim.sim.effects import Effect
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.weather import Sky, Weather
from f1sim.sim.wheels import Wheels

CAR = "f1-2025-calibrated"


class Slipstream(Effect):
    def before(self, sim, cond, actions):
        cond[:, COND["drag"]] *= 0.8


def braking(params=DiscParams(), speed=70.0, steer=0.0, pedal=-1.0, steps=12, before=(), setup=None, wake=1.0):
    discs = Discs(params)
    sim = BatchSim(["Monza"], 1, CAR, plain=True, wearing=True, effects=[*before, Wheels(), discs])
    sim.free_drive = True
    sim.cond[:, COND["drag"]] = wake  # as a race sets it
    sim.fit(0, tyre_temp=100)
    sim.place(0, 100.0, speed=speed)
    if setup:
        discs.fit(0, **setup)
    for _ in range(steps):
        sim.step(np.array([[steer, pedal]]))
    return sim, discs


def test_discs_of_an_axle_are_equal_on_a_straight():
    sim, discs = braking()
    s = sim.condition.state
    np.testing.assert_allclose(discs.temp[0], [s.disc_front[0]] * 2 + [s.disc_rear[0]] * 2, atol=1.0)
    assert discs.temp[0, 0] > 420


def test_the_inner_front_disc_gets_less_heat_in_a_corner_when_the_tyres_are_at_their_limit():
    sim, discs = braking(steer=0.5)          # to the left: the left wheels are the inner ones
    left, right = discs.temp[0, :2]
    assert right > left + 3
    assert (left + right) / 2 == pytest.approx(sim.condition.state.disc_front[0])


def test_a_light_pedal_heats_both_discs_alike_even_in_a_corner():
    _, discs = braking(steer=0.15, pedal=-0.15)
    assert abs(discs.temp[0, 0] - discs.temp[0, 1]) < 1.0


def test_the_effect_changes_nothing_on_the_road_unless_ducts_or_dirty_air_are_asked_for():
    plain = BatchSim(["Monza"], 1, CAR, plain=True, wearing=True, effects=[Slipstream(), Wheels()])
    plain.free_drive = True
    plain.fit(0, tyre_temp=100)
    plain.place(0, 100.0, speed=70.0)
    for _ in range(12):
        plain.step(np.array([[0.3, -1.0]]))
    sim, _ = braking(steer=0.3, before=(Slipstream(),))
    assert sim.v[0] == plain.v[0] and sim.condition.state.disc_front[0] == plain.condition.state.disc_front[0]


def test_dirty_air_keeps_the_discs_hotter():
    hot, usual = (braking(DiscParams(dirty_air=d), pedal=0.0, steps=200, wake=0.8)[1].temp[0] for d in (1.5, 0.0))
    assert np.all(hot > usual + 1)


def test_less_drag_from_wind_or_thin_air_is_no_dirty_air_for_the_discs():
    one, other = (braking(DiscParams(dirty_air=d), pedal=0.0, steps=50, before=(Slipstream(),))[1].temp[0] for d in (1.5, 0.0))
    assert np.array_equal(one, other)


def test_open_ducts_cool_the_discs_and_cost_drag():
    opened, usual = (braking(pedal=0.0, steps=100, setup=dict(front=f, rear=f)) for f in (1.0, 0.0))
    assert np.all(opened[1].temp < usual[1].temp - 1)
    assert opened[0].force[0, FORCE["drag"]] / opened[0].v[0]**2 > usual[0].force[0, FORCE["drag"]] / usual[0].v[0]**2


def test_the_telemetry_fills_its_four_channels():
    sim, discs = braking()
    log = Telemetry(sim)
    have = {ch.name for ch in log.channels if ch.modelled}
    assert {"brake_temp_fl", "brake_temp_fr", "brake_temp_rl", "brake_temp_rr"} <= have


def test_new_cars_start_with_equal_discs():
    sim, discs = braking(steer=0.5)
    sim.place(0, 100.0, speed=50.0)
    assert discs.temp[0, 0] == discs.temp[0, 1]


@pytest.mark.parametrize("bad", [dict(dirty_air=-1), dict(duct_air=1.0), dict(duct_drag=np.nan)])
def test_bad_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        DiscParams(**bad)


def test_ducts_open_only_so_far():
    _, discs = braking(steps=1)
    with pytest.raises(ValueError, match="front"):
        discs.fit(0, front=1.5)


def test_thin_air_leaves_the_discs_hotter_and_dense_air_changes_nothing():
    def after(altitude, thin=True):
        sky = Sky(Weather(altitude=altitude, air_temp=20.9))    # 1.2 kg/m^3 at sea level
        sim, discs = braking(DiscParams(thin_air=thin), before=(sky,), pedal=-0.3, steps=60)
        return discs.temp[0].mean()

    assert after(2200.0) > after(2200.0, thin=False) + 1
    assert after(0.0) == pytest.approx(after(0.0, thin=False), abs=0.05)
