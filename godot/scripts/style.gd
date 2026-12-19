extends RefCounted
## Colours and number formats shared by the displays.

const PANEL: Color = Color(0.04, 0.05, 0.07, 0.82)
const ROW: Color = Color(0.15, 0.18, 0.23, 0.90)
const TEXT: Color = Color(0.96, 0.97, 0.98)
const DIM: Color = Color(0.62, 0.66, 0.72)
const GOOD: Color = Color(0.25, 0.80, 0.55)
const BAD: Color = Color(0.95, 0.35, 0.25)


static func lap_time(seconds: float) -> String:
	if is_nan(seconds) or seconds < 0.0:
		return "-"
	var minutes: int = floori(seconds / 60.0)
	return "%d:%06.3f" % [minutes, seconds - 60.0 * minutes]


static func gap(seconds: float) -> String:
	return "-" if is_nan(seconds) else "+%.3f" % maxf(seconds, 0.0)


static func clock(seconds: float) -> String:
	var whole: int = floori(seconds)
	return "%d:%02d" % [floori(whole / 60.0), whole % 60]


## Only inside `_draw` of the canvas item it writes on.
static func write(on: CanvasItem, text: String, place: Vector2, size: int, color: Color = TEXT, width: float = -1.0,
		align: HorizontalAlignment = HORIZONTAL_ALIGNMENT_LEFT) -> void:
	on.draw_string(ThemeDB.fallback_font, place, text, align, width, size, color)
