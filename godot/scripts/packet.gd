extends RefCounted
## Reads the packets of src/f1sim/viewer/replay.py. Live packets and the records of a replay file are the same.

const Axes := preload("res://scripts/axes.gd")

const VERSION: int = 1
const STATE: int = 1
const META: int = 2
const UNKNOWN: int = 255
const DRS: int = 1
const OFF_TRACK: int = 2
const OUT: int = 4
const FINISHED: int = 8

# Byte offsets. tests/test_godot_stream.py compares these lines with the Python side.
const HEADER_BYTES: int = 28
const CAR_BYTES: int = 76
const HEAD: Dictionary = {"magic": 0, "version": 4, "kind": 6, "frame": 8, "cars": 12, "time": 16, "rate": 24}
const CAR: Dictionary = {"x": 0, "y": 4, "height": 8, "heading": 12, "pitch": 16, "roll": 20, "steer": 24, "speed": 28, "throttle": 32, "brake": 36, "distance": 40, "gap_leader": 44, "gap_ahead": 48, "lap_time": 52, "last_lap": 56, "best_lap": 60, "gear": 64, "compound": 65, "flags": 66, "position": 67, "lap": 68, "spawns": 70, "tyre_laps": 72}


class CarState extends RefCounted:
	var place: Vector3
	var turn: Vector3
	var steer: float
	var speed: float
	var throttle: float
	var brake: float
	var distance: float
	var gap_leader: float
	var gap_ahead: float
	var lap_time: float
	var last_lap: float
	var best_lap: float
	var gear: int
	var compound: int
	var flags: int
	var position: int
	var lap: int
	var spawns: int
	var tyre_laps: int


class Frame extends RefCounted:
	var time: float
	var rate: float
	var cars: Array[CarState] = []


## STATE or META, or 0 for anything this viewer cannot read.
static func kind_of(bytes: PackedByteArray) -> int:
	if bytes.size() < HEADER_BYTES or bytes.slice(0, 4).get_string_from_ascii() != "F1GV":
		return 0
	if bytes.decode_u16(HEAD["version"]) != VERSION:
		push_warning("packet of version %d, this viewer reads %d" % [bytes.decode_u16(HEAD["version"]), VERSION])
		return 0
	var kind: int = bytes.decode_u8(HEAD["kind"])
	if kind == STATE and bytes.size() != HEADER_BYTES + CAR_BYTES * bytes.decode_u16(HEAD["cars"]):
		return 0
	return kind


static func meta_text(bytes: PackedByteArray) -> String:
	return bytes.slice(HEADER_BYTES).get_string_from_utf8()


static func read_frame(bytes: PackedByteArray) -> Frame:
	var frame: Frame = Frame.new()
	frame.time = bytes.decode_double(HEAD["time"])
	frame.rate = bytes.decode_float(HEAD["rate"])
	for c: int in bytes.decode_u16(HEAD["cars"]):
		frame.cars.append(_read_car(bytes, HEADER_BYTES + c * CAR_BYTES))
	return frame


static func _read_car(bytes: PackedByteArray, at: int) -> CarState:
	var car: CarState = CarState.new()
	car.place = Axes.place(_float(bytes, at, "x"), _float(bytes, at, "y"), _float(bytes, at, "height"))
	car.turn = Axes.turn(_float(bytes, at, "heading"), _float(bytes, at, "pitch"), _float(bytes, at, "roll"))
	car.steer = _float(bytes, at, "steer")
	car.speed = _float(bytes, at, "speed")
	car.throttle = _float(bytes, at, "throttle")
	car.brake = _float(bytes, at, "brake")
	car.distance = _float(bytes, at, "distance")
	car.gap_leader = _float(bytes, at, "gap_leader")
	car.gap_ahead = _float(bytes, at, "gap_ahead")
	car.lap_time = _float(bytes, at, "lap_time")
	car.last_lap = _float(bytes, at, "last_lap")
	car.best_lap = _float(bytes, at, "best_lap")
	car.gear = bytes.decode_u8(at + CAR["gear"])
	car.compound = bytes.decode_u8(at + CAR["compound"])
	car.flags = bytes.decode_u8(at + CAR["flags"])
	car.position = bytes.decode_u8(at + CAR["position"])
	car.lap = bytes.decode_u16(at + CAR["lap"])
	car.spawns = bytes.decode_u16(at + CAR["spawns"])
	car.tyre_laps = bytes.decode_u16(at + CAR["tyre_laps"])
	return car


static func _float(bytes: PackedByteArray, at: int, field: String) -> float:
	return bytes.decode_float(at + CAR[field])
