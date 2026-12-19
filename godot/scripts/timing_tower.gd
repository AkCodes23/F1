extends Control
## Order, gaps, tyres and lap times.

const Packet := preload("res://scripts/packet.gd")
const CarView := preload("res://scripts/car_view.gd")
const Builder := preload("res://scripts/car_builder.gd")
const Style := preload("res://scripts/style.gd")

enum Column { TO_LEADER, TO_CAR_AHEAD, LAST_LAP, BEST_LAP }

const TITLES: Array[String] = ["to leader", "to car ahead", "last lap", "best lap"]
const LETTERS: Array[String] = ["S", "M", "H", "I", "W"]
const WIDTH: float = 330.0
const HEAD: float = 52.0
const ROW_HEIGHT: float = 25.0

var column: int = Column.TO_LEADER
var followed: int = 0

var _meta: Dictionary = {}
var _title: String = ""
var _frame: Packet.Frame


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	position = Vector2(20.0, 20.0)


func describe(meta: Dictionary, title: String) -> void:
	_meta = meta
	_title = title


func next_column() -> void:
	column = (column + 1) % TITLES.size()
	queue_redraw()


func show_frame(frame: Packet.Frame) -> void:
	_frame = frame
	queue_redraw()


## Car numbers from first to last; cars that are out come at the end.
func order() -> Array[int]:
	var cars: Array[int] = []
	if _frame == null:
		return cars
	for c: int in _frame.cars.size():
		cars.append(c)
	cars.sort_custom(func(a: int, b: int) -> bool: return _rank(a) < _rank(b))
	return cars


func _rank(c: int) -> int:
	var place: int = _frame.cars[c].position
	return place if place > 0 else 1000 + c


func _draw() -> void:
	if _frame == null or _meta.is_empty():
		return
	var entries: Array = _meta["cars"]
	var cars: Array[int] = order()
	draw_rect(Rect2(0.0, 0.0, WIDTH, HEAD + ROW_HEIGHT * cars.size() + 6.0), Style.PANEL)
	Style.write(self, _title, Vector2(12.0, 22.0), 18, Style.TEXT, WIDTH - 24.0)
	Style.write(self, _lap_text(cars), Vector2(12.0, 42.0), 13, Style.DIM)
	Style.write(self, TITLES[column], Vector2(WIDTH - 152.0, 42.0), 13, Style.DIM, 100.0, HORIZONTAL_ALIGNMENT_RIGHT)
	for row: int in cars.size():
		if cars[row] < entries.size():
			_draw_row(HEAD + ROW_HEIGHT * row, _frame.cars[cars[row]], entries[cars[row]], cars[row] == followed)


func _draw_row(top: float, car: Packet.CarState, entry: Dictionary, chosen: bool) -> void:
	var base: float = top + 17.0
	var color: Color = Style.DIM if car.position == 0 else Style.TEXT
	if chosen:
		draw_rect(Rect2(4.0, top, WIDTH - 8.0, ROW_HEIGHT - 2.0), Style.ROW)
		draw_rect(Rect2(0.0, top, 3.0, ROW_HEIGHT - 2.0), Style.TEXT)
	if car.position > 0:
		Style.write(self, str(car.position), Vector2(8.0, base), 15, color, 22.0, HORIZONTAL_ALIGNMENT_RIGHT)
	draw_rect(Rect2(38.0, top + 3.0, 5.0, ROW_HEIGHT - 8.0), Builder.rgb(entry["body"]))
	draw_rect(Rect2(43.0, top + 3.0, 3.0, ROW_HEIGHT - 8.0), Builder.rgb(entry["accent"]))
	Style.write(self, str(entry["name"]).left(16), Vector2(54.0, base), 15, color)
	Style.write(self, _value(car), Vector2(WIDTH - 152.0, base), 15, color, 100.0, HORIZONTAL_ALIGNMENT_RIGHT)
	if car.compound < LETTERS.size():
		draw_arc(Vector2(WIDTH - 34.0, top + 11.5), 8.0, 0.0, TAU, 24, CarView.compound_color(car.compound), 2.5, true)
		Style.write(self, LETTERS[car.compound], Vector2(WIDTH - 42.0, top + 15.5), 11, color, 16.0, HORIZONTAL_ALIGNMENT_CENTER)
		Style.write(self, str(car.tyre_laps), Vector2(WIDTH - 24.0, base), 12, Style.DIM, 18.0, HORIZONTAL_ALIGNMENT_RIGHT)


func _value(car: Packet.CarState) -> String:
	if (car.flags & Packet.OUT) != 0:
		return "out"
	if column == Column.LAST_LAP:
		return Style.lap_time(car.last_lap)
	if column == Column.BEST_LAP:
		return Style.lap_time(car.best_lap)
	if car.position == 1:
		return "leader"
	return Style.gap(car.gap_leader if column == Column.TO_LEADER else car.gap_ahead)


func _lap_text(cars: Array[int]) -> String:
	if cars.is_empty():
		return ""
	var lap: int = _frame.cars[cars[0]].lap
	var laps: int = int(_meta.get("laps", 0))
	return "lap %d of %d" % [mini(lap, laps), laps] if laps > 0 else "lap %d" % lap
