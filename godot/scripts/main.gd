extends Node3D
## Joins a source of steps (live packets or a replay) to the picture. Options after `--` on the command line:
## --replay=FILE, --port=NUMBER, --quality=low|medium|high, --director (starts with the TV director on)

const Packet := preload("res://scripts/packet.gd")
const LiveSource := preload("res://scripts/live_source.gd")
const ReplaySource := preload("res://scripts/replay_source.gd")
const Circuit := preload("res://scripts/circuit.gd")
const CarView := preload("res://scripts/car_view.gd")
const CameraRig := preload("res://scripts/camera_rig.gd")
const WorldLight := preload("res://scripts/world_light.gd")
const Tower := preload("res://scripts/timing_tower.gd")
const Strip := preload("res://scripts/telemetry_strip.gd")
const ReplayBar := preload("res://scripts/replay_bar.gd")
const Director := preload("res://scripts/director.gd")

const PORT: int = 47820
const QUIET_S: float = 2.0
const SKIP_S: float = 5.0
const KEYS: String = """C  next camera (1-5)    T  TV director    Tab  next car (Shift: previous)    G  timing column    Q  quality    H  hide displays    F11  full screen    Esc  quit
Replay:  Space  pause    - +  speed    Left Right  5 s back or on    L  back to live    Drop a .f1replay file on the window to play it
Free camera (5):  W A S D  move    E C  up, down    Shift  faster    right mouse button  look"""

var _port: int = PORT
var _live: LiveSource = LiveSource.new()
var _replay: ReplaySource              # null while live
var _source_problem: String = ""
var _circuit_problem: String = ""
var _meta: Dictionary = {}
var _meta_version: int = -1
var _circuit_name: String = ""
var _circuit: Circuit
var _cars: Array[CarView] = []
var _followed: int = 0

var _light: WorldLight = WorldLight.new()
var _rig: CameraRig = CameraRig.new()
var _director: Director = Director.new()
var _screen: CanvasLayer = CanvasLayer.new()
var _tower: Tower = Tower.new()
var _strip: Strip = Strip.new()
var _bar: ReplayBar = ReplayBar.new()
var _help: Label = Label.new()
var _message: Label = Label.new()


func _ready() -> void:
	add_child(_light)
	add_child(_rig)
	_build_screen()
	get_window().files_dropped.connect(_on_files_dropped)
	var replay: String = ""
	for option: String in OS.get_cmdline_user_args():
		if option.begins_with("--replay="):
			replay = option.trim_prefix("--replay=")
		elif option.begins_with("--port="):
			_port = option.trim_prefix("--port=").to_int()
		elif option == "--director":
			_director.toggle()
		elif option.begins_with("--quality="):
			_light.set_level(maxi(WorldLight.NAMES.find(option.trim_prefix("--quality=")), 0))
	if _live.open(_port) != OK:
		_source_problem = "port %d is in use, probably by another viewer" % _port
	if replay != "":
		_play(replay)


func _build_screen() -> void:
	add_child(_screen)
	_screen.add_child(_tower)
	_screen.add_child(_strip)
	_screen.add_child(_bar)
	for label: Label in [_help, _message]:
		label.mouse_filter = Control.MOUSE_FILTER_IGNORE
		label.add_theme_color_override("font_outline_color", Color.BLACK)
		label.add_theme_constant_override("outline_size", 4)
		_screen.add_child(label)
	_help.text = KEYS
	_help.add_theme_font_size_override("font_size", 12)
	_message.add_theme_font_size_override("font_size", 20)


func _on_files_dropped(files: PackedStringArray) -> void:
	_play(files[0])


func _play(path: String) -> void:
	var replay: ReplaySource = ReplaySource.new()
	_source_problem = replay.open(path)
	if _source_problem == "":
		_use(replay)


## Show this replay, or the live simulation if it is null.
func _use(replay: ReplaySource) -> void:
	if _replay != null:
		_replay.close()
	_replay = replay
	_source_problem = ""
	_meta_version = -1
	_bar.control(replay)
	_rig.cut()


func _process(delta: float) -> void:
	_live.poll(delta)   # also during a replay, so that old packets do not pile up
	if _replay != null:
		_replay.poll(delta)
		_show(_replay.meta, _replay.meta_version, _replay.before, _replay.after, _replay.blend, delta,
			0.0 if _replay.paused else _replay.speed())
	elif _live.before != null:
		_show(_live.meta, _live.meta_version, _live.before, _live.after, _live.blend, delta,
			0.0 if _live.silence > QUIET_S else _live.after.rate)
	_arrange()


func _show(meta: Dictionary, version: int, before: Packet.Frame, after: Packet.Frame, blend: float, delta: float, rate: float) -> void:
	if meta.is_empty():
		return
	if version != _meta_version:
		_meta_version = version
		_describe(meta)
	var count: int = mini(_cars.size(), mini(before.cars.size(), after.cars.size()))
	if count == 0:
		return
	for c: int in count:
		_cars[c].show_between(before.cars[c], after.cars[c], blend, delta, rate)
	_followed = clampi(_followed, 0, count - 1)
	if _director.is_cut(after, _followed, delta):
		_followed = clampi(_director.car_to_show(after, _followed), 0, count - 1)
		_rig.set_mode(_director.camera())
	var car: Packet.CarState = after.cars[_followed]
	_rig.follow(_cars[_followed], car.distance, car.speed, delta)
	_tower.followed = _followed
	_tower.show_frame(after)
	var entry: Dictionary = _meta["cars"][_followed]
	_strip.show_car(car, str(entry["name"]))


## New names, cars or circuit. Only what is different is built again.
func _describe(meta: Dictionary) -> void:
	if _looks(meta) != _looks(_meta):
		for old: CarView in _cars:
			old.queue_free()
		_cars.clear()
		for entry: Dictionary in meta["cars"]:
			var car: CarView = CarView.new()
			car.build(entry, meta)
			add_child(car)
			_cars.append(car)
	_meta = meta
	if str(meta["circuit"]) != _circuit_name:
		_load_circuit(str(meta["circuit"]))
	_tower.describe(meta, str(_circuit.about.get("title", meta["track"])))


## What decides how the cars look; names may change without building them again.
func _looks(meta: Dictionary) -> Array:
	var looks: Array = [meta.get("car_length"), meta.get("car_width"), meta.get("wheelbase")]
	for entry: Dictionary in meta.get("cars", []):
		looks.append([entry["number"], entry["body"], entry["accent"], entry["pattern"], entry["second"]])
	return looks


func _load_circuit(circuit: String) -> void:
	if _circuit != null:
		_circuit.queue_free()
	_circuit_name = circuit
	_circuit = Circuit.new()
	add_child(_circuit)
	_circuit_problem = "bad circuit name"
	if circuit.is_valid_filename():   # it came from outside, so it may not point to another folder
		_circuit_problem = _circuit.load_file(ProjectSettings.globalize_path("res://circuits/%s.f1circuit" % circuit))
	if _circuit_problem == "":
		_light.suit(_circuit.about)
	else:
		_circuit.make_plain()
	_rig.suit(_circuit.about)


func _arrange() -> void:
	var area: Vector2 = get_viewport().get_visible_rect().size
	_strip.position = Vector2((area.x - Strip.AREA.x) / 2.0, area.y - Strip.AREA.y - 72.0)
	_bar.position = Vector2((area.x - _bar.size.x) / 2.0, area.y - Strip.AREA.y - 118.0)
	_help.position = Vector2(20.0, area.y - 64.0)
	_message.position = Vector2(370.0, 24.0)
	_message.text = _status()


func _status() -> String:
	if _source_problem != "":
		return _source_problem
	if _replay == null and _live.before == null:
		return "waiting for the simulator on port %d" % _port
	if _replay == null and _live.silence > QUIET_S:
		return "the simulator has stopped sending"
	return _circuit_problem


func _follow_next(step: int) -> void:
	var order: Array[int] = _tower.order()
	if not order.is_empty():
		_followed = order[posmod(order.find(_followed) + step, order.size())]
		_rig.cut()


func _unhandled_key_input(event: InputEvent) -> void:
	var key: InputEventKey = event as InputEventKey
	if key == null or not key.pressed:
		return
	if key.keycode == KEY_LEFT:
		_bar.skip(-SKIP_S)
	elif key.keycode == KEY_RIGHT:
		_bar.skip(SKIP_S)
	elif not key.echo:
		_on_key(key)


func _on_key(key: InputEventKey) -> void:
	match key.keycode:
		KEY_ESCAPE:
			get_tree().quit()
		KEY_T:
			_director.toggle()
		KEY_TAB:
			_director.on = false
			_follow_next(-1 if key.shift_pressed else 1)
		KEY_C:
			if _rig.mode != CameraRig.Mode.FREE:   # there it means down
				_director.on = false
				_rig.set_mode(_rig.mode + 1)
		KEY_1, KEY_2, KEY_3, KEY_4, KEY_5:
			_director.on = false
			_rig.set_mode(key.keycode - KEY_1)
		KEY_G:
			_tower.next_column()
		KEY_Q:
			_light.set_level(_light.level + 1)
		KEY_H:
			_screen.visible = not _screen.visible
		KEY_F11:
			_toggle_full_screen()
		KEY_SPACE:
			_bar.toggle_pause()
		KEY_MINUS, KEY_KP_SUBTRACT:
			_bar.change_speed(-1)
		KEY_EQUAL, KEY_PLUS, KEY_KP_ADD:
			_bar.change_speed(1)
		KEY_L:
			if _replay != null:
				_use(null)


func _toggle_full_screen() -> void:
	var window: Window = get_window()
	window.mode = Window.MODE_WINDOWED if window.mode == Window.MODE_FULLSCREEN else Window.MODE_FULLSCREEN
