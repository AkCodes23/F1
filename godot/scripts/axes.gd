extends RefCounted
## The simulator's axes in Godot's. The meshes are converted the same way in godot_export.py, which explains it.
##
## Simulator: x and y on the ground, left turns positive, pitch + nose up, roll + left side up.
## Godot: Y up, right-handed, a car looks along -Z.


static func place(x: float, y: float, height: float) -> Vector3:
	return Vector3(x, height, -y)


static func turn(heading: float, pitch: float, roll: float) -> Vector3:
	return Vector3(pitch, heading - PI / 2.0, -roll)
