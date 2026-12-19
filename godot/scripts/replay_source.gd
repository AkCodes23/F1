extends RefCounted
## A recorded file, read step by step from disk. Same fields as live_source.gd, plus pause, speed and place.

const Packet := preload("res://scripts/packet.gd")

const FILE_VERSION: int = 1
const FILE_HEADER_BYTES: int = 16
const SPEEDS: Array[float] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

var meta: Dictionary = {}
var meta_version: int = 0
var before: Packet.Frame
var after: Packet.Frame
var blend: float = 0.0
var silence: float = 0.0
var paused: bool = false
var at: float = 0.0             # s into the replay
var duration: float = 0.0

var _file: FileAccess
var _start: int
var _record: int
var _count: int
var _dt: float
var _speed: int = 3
var _before_index: int = -1
var _after_index: int = -1


## Empty if the file was opened, otherwise what is wrong with it.
func open(path: String) -> String:
	_file = FileAccess.open(path, FileAccess.READ)
	if _file == null:
		return "cannot open %s" % path
	var head: PackedByteArray = _file.get_buffer(FILE_HEADER_BYTES)
	if head.size() < FILE_HEADER_BYTES or head.slice(0, 4).get_string_from_ascii() != "F1RP":
		return "%s is not a replay" % path
	if head.decode_u16(4) != FILE_VERSION:
		return "replay of version %d, this viewer reads %d" % [head.decode_u16(4), FILE_VERSION]
	var meta_bytes: int = head.decode_u32(8)
	var parsed: Variant = JSON.parse_string(_file.get_buffer(meta_bytes).get_string_from_utf8())
	_dt = head.decode_float(12)
	if not parsed is Dictionary or _dt <= 0.0:
		return "%s is damaged" % path
	_start = FILE_HEADER_BYTES + meta_bytes
	_record = Packet.HEADER_BYTES + head.decode_u16(6) * Packet.CAR_BYTES
	_count = floori(float(_file.get_length() - _start) / _record)
	if _count < 1:
		return "%s has no steps" % path
	meta = parsed
	meta_version = 1
	duration = (_count - 1) * _dt
	return ""


func close() -> void:
	if _file != null:
		_file.close()


func speed() -> float:
	return SPEEDS[_speed]


func change_speed(step: int) -> void:
	_speed = clampi(_speed + step, 0, SPEEDS.size() - 1)


func seek(seconds: float) -> void:
	at = clampf(seconds, 0.0, duration)


func poll(delta: float) -> void:
	if not paused:
		seek(at + delta * speed())
	var exact: float = at / _dt
	var k: int = clampi(floori(exact), 0, _count - 1)
	var next: int = mini(k + 1, _count - 1)
	if k != _before_index:
		before = after if k == _after_index else _read(k)
		_before_index = k
	if next != _after_index:
		after = _read(next)
		_after_index = next
	blend = clampf(exact - k, 0.0, 1.0)


func _read(k: int) -> Packet.Frame:
	_file.seek(_start + k * _record)
	return Packet.read_frame(_file.get_buffer(_record))
