"""The race viewer's session with race control: flags, safety car and penalties reach drivers, standings and telemetry."""
from f1sim.race.control import GREEN
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.pages import pages


def test_a_wreck_on_the_road_brings_out_race_control_in_the_session():
    session = RaceSession("Monza", cars=6, laps=2)
    for _ in range(200):
        session.step()
    session.race.out[2] = True
    for _ in range(400):
        session.step()
    assert session.control.state != GREEN and session.control.flags.any()
    assert any("SAFETY CAR" in text for _, text in session.control.messages)
    assert session.telemetry.latest(0)["race_control"] == session.control.state
    assert session.message() == session.control.messages[-1][1]


def test_the_standings_count_a_time_penalty_at_the_flag():
    session = RaceSession("Monza", cars=3, laps=1)
    session.race.finish_time[:] = [80.0, 81.0, 90.0]
    session.race.flag_laps[:] = 1
    session.control.give(0, "5 s", "speeding")
    assert [c for c, _ in session.standings()] == [1, 0, 2]


def test_the_session_shows_a_page_for_race_control_and_one_for_damage():
    session = RaceSession("Monza", cars=2, laps=1)
    assert {"Race control", "Damage"} <= {page.title for page in pages(session.telemetry.channels)}
