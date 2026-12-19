extends RefCounted
## Chooses car and camera the way a TV broadcast does: the closest fight, seen from changing places.

const Packet := preload("res://scripts/packet.gd")
const CameraRig := preload("res://scripts/camera_rig.gd")

const SHOT_S: float = 9.0             # length of a shot
const FIGHT_S: float = 1.0            # gap to the car ahead that counts as a fight
const PLACE_WORTH_S: float = 0.03     # a fight one place further back must be closer by this much
const AGAIN_S: float = 0.4            # the car just shown must be closer by this much to be shown again
const SHOTS: Array[int] = [CameraRig.Mode.TRACKSIDE, CameraRig.Mode.HELICOPTER, CameraRig.Mode.TRACKSIDE,
	CameraRig.Mode.ONBOARD, CameraRig.Mode.TRACKSIDE, CameraRig.Mode.CHASE]

var on: bool = false

var _left: float = 0.0
var _shot: int = -1


func toggle() -> void:
	on = not on
	_left = 0.0


## True when a new shot starts; then `car_to_show` and `camera` say what it is.
func is_cut(frame: Packet.Frame, followed: int, delta: float) -> bool:
	if not on:
		return false
	_left -= delta
	var gone: bool = followed >= frame.cars.size() or (frame.cars[followed].flags & Packet.OUT) != 0
	if _left > 0.0 and not gone:
		return false
	_left = SHOT_S
	_shot = (_shot + 1) % SHOTS.size()
	return true


func camera() -> int:
	return SHOTS[maxi(_shot, 0)]


## The car behind in the closest fight, or the leader when nobody fights.
func car_to_show(frame: Packet.Frame, followed: int) -> int:
	var best: int = -1
	var leader: int = followed
	var least: float = INF
	for c: int in frame.cars.size():
		var car: Packet.CarState = frame.cars[c]
		if car.position == 0 or (car.flags & (Packet.OUT | Packet.FINISHED)) != 0:
			continue
		if car.position == 1:
			leader = c
		elif not is_nan(car.gap_ahead) and car.gap_ahead < FIGHT_S:
			var worth: float = car.gap_ahead + PLACE_WORTH_S * car.position + (AGAIN_S if c == followed else 0.0)
			if worth < least:
				least = worth
				best = c
	return best if best >= 0 else leader
