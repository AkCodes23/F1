extends RefCounted
## Packets from a simulation running now. The picture trails it a little, so there is always a next step to move to.

const Packet := preload("res://scripts/packet.gd")

const HOST: String = "127.0.0.1"
const DELAY_S: float = 0.12     # of real time
const CATCH_UP: float = 3.0     # 1/s: how quickly the picture's clock is pulled to the simulator's
const KEEP: int = 64

var meta: Dictionary = {}
var meta_version: int = 0       # goes up when `meta` changes
var before: Packet.Frame
var after: Packet.Frame
var blend: float = 0.0
var silence: float = INF        # s since the last packet

var _udp: PacketPeerUDP = PacketPeerUDP.new()
var _meta_text: String = ""
var _frames: Array[Packet.Frame] = []
var _shown: float = 0.0


func open(port: int) -> Error:
	return _udp.bind(port, HOST)


func close() -> void:
	_udp.close()


func poll(delta: float) -> void:
	silence += delta
	while _udp.get_available_packet_count() > 0:
		var bytes: PackedByteArray = _udp.get_packet()
		if _udp.get_packet_error() == OK:
			_take(bytes)
	if not _frames.is_empty():
		_advance(delta)


func _take(bytes: PackedByteArray) -> void:
	match Packet.kind_of(bytes):
		Packet.META:
			_take_meta(Packet.meta_text(bytes))
		Packet.STATE:
			_take_frame(Packet.read_frame(bytes))


func _take_meta(text: String) -> void:
	silence = 0.0
	if text == _meta_text:
		return
	var parsed: Variant = JSON.parse_string(text)
	if parsed is Dictionary:
		_meta_text = text
		meta = parsed
		meta_version += 1


func _take_frame(frame: Packet.Frame) -> void:
	silence = 0.0
	if not _frames.is_empty():
		var last: Packet.Frame = _frames.back()
		var step: float = frame.time - last.time
		if step < 0.0 or step > 2.0 * maxf(frame.rate, 1.0) or frame.cars.size() != last.cars.size():
			_frames.clear()  # another run, or a jump: do not glide there
		elif step == 0.0:
			return
	if _frames.is_empty():
		_shown = frame.time
	_frames.append(frame)
	if _frames.size() > KEEP:
		_frames.pop_front()


func _advance(delta: float) -> void:
	var last: Packet.Frame = _frames.back()
	var target: float = last.time - maxf(0.1, DELAY_S * last.rate)
	_shown += delta * last.rate
	var late: float = target - _shown
	_shown = target if absf(late) > maxf(1.0, last.rate) else _shown + late * minf(1.0, CATCH_UP * delta)
	_shown = minf(_shown, last.time)
	while _frames.size() > 2 and _frames[1].time <= _shown:
		_frames.pop_front()
	before = _frames[0]
	after = _frames[1] if _frames.size() > 1 else before
	var span: float = after.time - before.time
	blend = clampf((_shown - before.time) / span, 0.0, 1.0) if span > 0.0 else 0.0
