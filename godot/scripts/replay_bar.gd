extends PanelContainer
## Pause, speed and place in a replay. It works on the replay itself, which the main script hands over.

const ReplaySource := preload("res://scripts/replay_source.gd")
const Style := preload("res://scripts/style.gd")

var _replay: ReplaySource
var _pause: Button = Button.new()
var _speed: Label = Label.new()
var _place: HSlider = HSlider.new()
var _time: Label = Label.new()


func _ready() -> void:
	var back: StyleBoxFlat = StyleBoxFlat.new()
	back.bg_color = Style.PANEL
	back.content_margin_left = 10.0
	back.content_margin_right = 10.0
	add_theme_stylebox_override("panel", back)
	var row: HBoxContainer = HBoxContainer.new()
	row.add_theme_constant_override("separation", 10)
	add_child(row)
	_pause.custom_minimum_size = Vector2(70.0, 0.0)
	_pause.focus_mode = Control.FOCUS_NONE   # the keyboard belongs to the viewer
	_pause.pressed.connect(toggle_pause)
	row.add_child(_pause)
	row.add_child(_button("slower", -1))
	_speed.custom_minimum_size = Vector2(50.0, 0.0)
	_speed.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	row.add_child(_speed)
	row.add_child(_button("faster", 1))
	_place.custom_minimum_size = Vector2(420.0, 0.0)
	_place.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	_place.focus_mode = Control.FOCUS_NONE
	_place.step = 0.05
	_place.value_changed.connect(_on_moved)
	row.add_child(_place)
	row.add_child(_time)
	hide()


func _button(title: String, step: int) -> Button:
	var made: Button = Button.new()
	made.text = title
	made.focus_mode = Control.FOCUS_NONE
	made.pressed.connect(change_speed.bind(step))
	return made


## null for a live simulation, which has nothing to control here.
func control(replay: ReplaySource) -> void:
	_replay = null   # changing the slider's range may move it, which must not move the replay
	visible = replay != null
	if replay != null:
		_place.max_value = maxf(replay.duration, 0.05)
	_replay = replay


func toggle_pause() -> void:
	if _replay == null:
		return
	if not _replay.paused and _replay.at >= _replay.duration:
		_replay.seek(0.0)   # at the end, play means again
	else:
		_replay.paused = not _replay.paused


func change_speed(step: int) -> void:
	if _replay != null:
		_replay.change_speed(step)


func skip(seconds: float) -> void:
	if _replay != null:
		_replay.seek(_replay.at + seconds)


func _on_moved(seconds: float) -> void:
	if _replay != null:
		_replay.seek(seconds)


func _process(_delta: float) -> void:
	if _replay == null:
		return
	_place.set_value_no_signal(_replay.at)
	_pause.text = "play" if _replay.paused or _replay.at >= _replay.duration else "pause"
	_speed.text = "%sx" % _replay.speed()
	_time.text = "%s / %s" % [Style.clock(_replay.at), Style.clock(_replay.duration)]
