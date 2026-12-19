# Godot viewer

Draws what the Python simulator computes. It has no physics of its own.

## Start
All commands run in the repository root. `godot` stands for the path of the Godot 4.8 program
(the standard edition, not .NET).

1. Start the viewer. It waits for the simulator.

       godot --path godot

2. Start a race in a second terminal. The first time on a circuit it writes that circuit to `godot/circuits/`.

       .venv\Scripts\python.exe -m f1sim.viewer.godot_stream race Spielberg --laps 3 --record out\race.f1replay

3. Watch it again: drop the `.f1replay` file on the window, or

       godot --path godot -- --replay=C:\full\path\to\out\race.f1replay

   The path must be complete, because Godot looks from its own folder.

Other options after the `--`: `--quality=low`, `medium` (normal) or `high`, `--port=47820`, and `--director`, which starts
with the TV director on. The director (key T) follows the closest fight and changes camera every 9 seconds; choosing a car
or a camera yourself switches it off.

## Replays without Godot

    .venv\Scripts\python.exe -m f1sim.viewer.godot_stream info out\race.f1replay
    .venv\Scripts\python.exe -m f1sim.viewer.godot_stream play out\race.f1replay --speed 2

`play` sends the recording to any viewer that listens. `src/f1sim/viewer/replay.py` describes the file and reads it
with numpy alone.

## If something is wrong
| What you see | What to do |
|---|---|
| "waiting for the simulator" | Start step 2, with the same port |
| "no circuit file", cars on a green plane | `.venv\Scripts\python.exe -m f1sim.viewer.godot_export Spielberg` (add `--car f1` for the simple car), then start the viewer again |
| It is slow | Press Q until the quality is low |

The keys are listed at the bottom of the window.
