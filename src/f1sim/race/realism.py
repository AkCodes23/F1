"""Which of the human and race-day features a race has. `Race.realism`; all off unless full_race.py turns them on."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Realism:
    blue_flags: bool = False    # lapped cars make way (giving_way.py)
    starts: bool = False        # five lights, reaction time and clutch (starts.py)
    slow_stops: bool = False    # pit stops that vary (slow_stops.py)
    pit_crew: bool = False      # crews, faults, releases, tyre sets and a record of every stop (pit_box.py)
    red_flags: bool = False     # a race can be stopped and started again (red_flag.py)
    form: bool = False          # laps that differ, small mistakes, fatigue (form.py)
    team_orders: bool = False   # cars of one team do not fight (team_orders.py)
    radio: bool = False         # lines for the window (radio.py)
    lock_ups: bool = False      # a foot that errs, and wheels that lock when it does (pedal_feel.py) [E], in no preset: attackers do not allow for it and touch
    team_cars: bool = False     # the cars and drivers of the eight teams differ as in 2025 (car/team_cars.py); needs the corrected car
    formation_lap: bool = False # a driven lap before the lights, so tyres and brakes are as warm as it leaves them (procedure.py)
    rolling_restart: bool = False   # the leader sets the pace after the safety car, and DRS waits a lap (procedure.py)

    def __post_init__(self):
        if any(not isinstance(value, bool) for value in vars(self).values()):
            raise ValueError("every feature is either True or False")


NOTHING = Realism()
RACE_DAY = Realism(blue_flags=True, starts=True, slow_stops=True, pit_crew=True, red_flags=True, form=True, radio=True)
SEASON = Realism(blue_flags=True, starts=True, slow_stops=True, pit_crew=True, red_flags=True, form=True, team_orders=True, radio=True)
GRAND_PRIX = replace(SEASON, team_cars=True, formation_lap=True, rolling_restart=True)     # the weekend of the eight teams (team_weekend.py)
