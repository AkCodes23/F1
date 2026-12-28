"""Where the DRS detection lines lay in 2025: a car within a second of another there may open its flap in the zone that follows.

From the circuit maps in the FIA's event notes of 2025, which name each line by its distance from a turn ("385m before Turn 17").
The places of the turns along the lap come from api.multiviewer.app and agree with our circuits to about 50 m [M]: the maps'
activation lines lie 0 to 170 m before the places where a real driver had his flap open, from which our zones come.
Catalunya's second line is given as "Safety Car Line 1" and read off the drawing [E]. "On", "entry" and "exit" of a turn count as the turn.
"""
from __future__ import annotations

# m from the start line, one for each zone of track/catalog_v2.py in their order round the lap; zones can share a line
DETECTION_2025 = {
    "Melbourne": (4520, 1900, 1900, 4520),
    "Shanghai": (3230, 5140),
    "Suzuka": (5000,),
    "Sakhir": (660, 2550, 4730),
    "Jeddah": (3170, 4240, 5510),
    "Imola": (3920,),
    "Monaco": (2740,),
    "Montreal": (1000, 2170, 2170),
    "Spielberg": (270, 1330, 3820),
    "Silverstone": (840, 3690),
    "Spa": (820, 6540),
    "Budapest": (4050, 4050),
    "Zandvoort": (2490, 3180),
    "Monza": (5230, 2760),
    "Baku": (640, 4970),
    "Singapore": (690, 2890, 2890, 4440),
    "Austin": (2300, 4750),
    "MexicoCity": (3900, 3900, 2830),
    "SaoPaulo": (440, 3340),
    "Lusail": (4500,),
    "YasMarina": (1170, 2730),
    "Miami": (1760, 3610, 4870),
    "Catalunya": (2780, 4200),
}
