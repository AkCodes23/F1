extends Node3D
## The cameras. Trackside posts come from the circuit file; the one nearest to the car takes over as it passes.

enum Mode { CHASE, ONBOARD, TRACKSIDE, HELICOPTER, FREE }

const MODES: int = 5
const ABOVE: Vector3 = Vector3(0.0, 0.7, 0.0)        # aim at the middle of the car, not at the road under it
const CHASE_BACK_M: float = 8.0
const CHASE_UP_M: float = 2.6
const CHASE_TURN: float = 6.0                        # 1/s: how quickly the camera swings behind the car
const ONBOARD_PLACE: Vector3 = Vector3(0.0, 1.22, 0.42)
const ONBOARD_TILT: float = -0.10
const HELICOPTER_BACK_M: float = 45.0
const HELICOPTER_UP_M: float = 38.0
const HELICOPTER_TURN: float = 0.7
const FRAME_M: float = 11.0                          # height of the picture at the car, for trackside zoom
const LOOK_AHEAD_S: float = 0.8
const STAY_M: float = 40.0                           # the next post must be nearer by this much, or the picture would flicker
const FREE_SPEED: float = 40.0
const MOUSE_TURN: float = 0.003

var mode: int = Mode.CHASE

var _camera: Camera3D = Camera3D.new()
var _posts: Array = []
var _length: float = 1.0
var _post: int = -1
var _yaw: float = 0.0
var _fresh: bool = true         # the first picture after a change does not glide


func _ready() -> void:
	_camera.near = 0.15
	_camera.far = 20000.0
	add_child(_camera)
	_camera.make_current()


func suit(about: Dictionary) -> void:
	_posts = about.get("cameras", [])
	_length = about.get("length", 1.0)
	cut()


## Jump to the next picture instead of gliding, for example after choosing another car.
func cut() -> void:
	_fresh = true
	_post = -1


func set_mode(wanted: int) -> void:
	mode = posmod(wanted, MODES)
	cut()


func follow(car: Node3D, distance: float, speed: float, delta: float) -> void:
	match mode:
		Mode.CHASE:
			_behind(car, CHASE_BACK_M, CHASE_UP_M, CHASE_TURN, 68.0, delta)
		Mode.HELICOPTER:
			_behind(car, HELICOPTER_BACK_M, HELICOPTER_UP_M, HELICOPTER_TURN, 40.0, delta)
		Mode.ONBOARD:
			_camera.fov = 72.0
			_camera.global_transform = car.global_transform * Transform3D(Basis(Vector3.RIGHT, ONBOARD_TILT), ONBOARD_PLACE)
		Mode.TRACKSIDE:
			if _posts.is_empty():
				_behind(car, HELICOPTER_BACK_M, HELICOPTER_UP_M, HELICOPTER_TURN, 40.0, delta)
			else:
				_trackside(car, distance + speed * LOOK_AHEAD_S, delta)
		Mode.FREE:
			_fly(delta)
	_fresh = false


func _behind(car: Node3D, back: float, up: float, turn: float, fov: float, delta: float) -> void:
	_yaw = car.rotation.y if _fresh else lerp_angle(_yaw, car.rotation.y, 1.0 - exp(-turn * delta))
	var behind: Vector3 = Vector3(sin(_yaw), 0.0, cos(_yaw)) * back   # a car looks along -Z
	behind.y = up - back * sin(car.rotation.x)
	_camera.fov = fov
	_camera.look_at_from_position(car.position + behind, car.position + ABOVE)


func _trackside(car: Node3D, distance: float, delta: float) -> void:
	var nearest: int = 0
	for k: int in _posts.size():
		if _away(k, distance) < _away(nearest, distance):
			nearest = k
	var moved: bool = _post < 0 or _away(nearest, distance) + STAY_M < _away(_post, distance)
	if moved:
		_post = nearest
	var place: Array = _posts[_post]["position"]
	var from: Vector3 = Vector3(place[0], place[1], place[2])
	var zoom: float = clampf(rad_to_deg(2.0 * atan(FRAME_M / 2.0 / maxf(from.distance_to(car.position), 1.0))), 5.0, 50.0)
	_camera.fov = zoom if moved or _fresh else lerpf(_camera.fov, zoom, 1.0 - exp(-4.0 * delta))
	_camera.look_at_from_position(from, car.position + ABOVE)


func _away(k: int, distance: float) -> float:
	return absf(wrapf(float(_posts[k]["s"]) - distance, -_length / 2.0, _length / 2.0))


func _fly(delta: float) -> void:
	var wish: Vector3 = Vector3(_held(KEY_D) - _held(KEY_A), _held(KEY_E) - _held(KEY_C), _held(KEY_S) - _held(KEY_W))
	var pace: float = FREE_SPEED * (5.0 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
	_camera.fov = 65.0
	_camera.position += _camera.basis * wish * pace * delta


func _held(key: Key) -> float:
	return 1.0 if Input.is_key_pressed(key) else 0.0


func _unhandled_input(event: InputEvent) -> void:
	var motion: InputEventMouseMotion = event as InputEventMouseMotion
	if motion == null or mode != Mode.FREE or not Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		return
	var turn: Vector3 = _camera.rotation
	turn.y -= motion.relative.x * MOUSE_TURN
	turn.x = clampf(turn.x - motion.relative.y * MOUSE_TURN, -1.5, 1.5)
	_camera.rotation = Vector3(turn.x, turn.y, 0.0)
