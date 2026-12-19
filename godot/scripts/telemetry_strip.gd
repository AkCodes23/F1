extends Control
## Speed, gear, pedals, steering and lap times of the followed car.

const Packet := preload("res://scripts/packet.gd")
const Style := preload("res://scripts/style.gd")

const AREA: Vector2 = Vector2(560.0, 92.0)
const STEER_FULL: float = 0.35     # rad at the road wheels that fills the bar

var _name: String = ""
var _car: Packet.CarState


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE


func show_car(car: Packet.CarState, title: String) -> void:
	_car = car
	_name = title
	queue_redraw()


func _draw() -> void:
	if _car == null:
		return
	draw_rect(Rect2(Vector2.ZERO, AREA), Style.PANEL)
	Style.write(self, str(roundi(absf(_car.speed) * 3.6)), Vector2(12.0, 50.0), 42, Style.TEXT, 90.0, HORIZONTAL_ALIGNMENT_RIGHT)
	Style.write(self, "km/h", Vector2(12.0, 74.0), 13, Style.DIM, 90.0, HORIZONTAL_ALIGNMENT_RIGHT)
	Style.write(self, str(_car.gear) if _car.gear != Packet.UNKNOWN else "-", Vector2(116.0, 50.0), 42)
	Style.write(self, "gear", Vector2(116.0, 74.0), 13, Style.DIM)
	_bar(22.0, "throttle", _car.throttle, Style.GOOD)
	_bar(44.0, "brake", _car.brake, Style.BAD)
	_steering(66.0)
	var open: bool = (_car.flags & Packet.DRS) != 0
	draw_rect(Rect2(376.0, 12.0, 44.0, 20.0), Style.GOOD if open else Style.ROW)
	Style.write(self, "DRS", Vector2(376.0, 27.0), 13, Style.PANEL if open else Style.DIM, 44.0, HORIZONTAL_ALIGNMENT_CENTER)
	if (_car.flags & Packet.OFF_TRACK) != 0:
		Style.write(self, "off track", Vector2(428.0, 27.0), 14, Style.BAD)
	Style.write(self, _name, Vector2(376.0, 52.0), 14, Style.TEXT, 176.0)
	Style.write(self, "lap %d   %s" % [_car.lap, Style.lap_time(_car.lap_time)], Vector2(376.0, 74.0), 14, Style.DIM)


func _bar(top: float, title: String, value: float, color: Color) -> void:
	Style.write(self, title, Vector2(160.0, top + 10.0), 12, Style.DIM)
	draw_rect(Rect2(220.0, top, 140.0, 12.0), Style.ROW)
	draw_rect(Rect2(220.0, top, 140.0 * clampf(value, 0.0, 1.0), 12.0), color)


func _steering(top: float) -> void:
	Style.write(self, "steering", Vector2(160.0, top + 10.0), 12, Style.DIM)
	draw_rect(Rect2(220.0, top, 140.0, 12.0), Style.ROW)
	var place: float = 290.0 - 70.0 * clampf(_car.steer / STEER_FULL, -1.0, 1.0)   # + is left
	draw_rect(Rect2(minf(place, 290.0), top, maxf(absf(place - 290.0), 2.0), 12.0), Style.TEXT)
