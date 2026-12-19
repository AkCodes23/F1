extends Node3D
## One car: built once from its description, then moved between two steps of the simulation.

const Builder := preload("res://scripts/car_builder.gd")
const Materials := preload("res://scripts/materials.gd")
const Packet := preload("res://scripts/packet.gd")

const WHEEL_RADIUS_M: float = 0.36
const FRONT_WIDTH_M: float = 0.31
const REAR_WIDTH_M: float = 0.40
const JUMP_M: float = 20.0          # further than this in one step is a restart, not driving
const FLAP_CLOSED: float = -0.56    # rad, front edge down; open lies flat
const FLAP_RATE: float = 6.0        # rad/s
const COMPOUNDS: Array[Color] = [Color(0.90, 0.12, 0.12), Color(0.96, 0.80, 0.10), Color(0.94, 0.94, 0.94),
	Color(0.15, 0.68, 0.25), Color(0.15, 0.40, 0.92)]   # soft, medium, hard, intermediate, wet
const NO_COMPOUND: Color = Color(0.35, 0.35, 0.37)

var _steering: Array[Node3D] = []   # the two front wheels turn about the upright
var _rolling: Array[Node3D] = []    # all four roll
var _wall: StandardMaterial3D = Materials.plain(NO_COMPOUND, 0.6)   # coloured ring on the tyre
var _flap: Node3D = Node3D.new()


static func compound_color(compound: int) -> Color:
	return COMPOUNDS[compound] if compound < COMPOUNDS.size() else NO_COMPOUND


func build(entry: Dictionary, meta: Dictionary) -> void:
	var shape: Node3D = Node3D.new()
	shape.scale = Vector3(float(meta["car_width"]) / 2.0, 1.0, float(meta["car_length"]) / 5.6)
	add_child(shape)
	var accent: StandardMaterial3D = Materials.plain(Builder.rgb(entry["accent"]), 0.35, 0.1)
	var carbon: StandardMaterial3D = Materials.plain(Builder.CARBON, 0.45, 0.2)
	shape.add_child(Builder.body(Builder.livery(entry)))
	shape.add_child(Builder.box(Vector3(1.45, 0.04, 3.5), Vector3(0.0, 0.07, 0.35), carbon))
	shape.add_child(Builder.halo(carbon))
	shape.add_child(Builder.box(Vector3(0.05, 0.22, 0.05), Vector3(0.0, 0.76, -0.52), carbon))
	shape.add_child(Builder.helmet(accent))
	var marker: Color = Color(0.98, 0.85, 0.10) if entry["second"] else Color(0.03, 0.03, 0.03)
	shape.add_child(Builder.box(Vector3(0.20, 0.06, 0.10), Vector3(0.0, 1.04, 0.45), Materials.plain(marker)))
	_add_wings(shape, accent, carbon)
	_add_number(shape, entry, 1.0)
	_add_number(shape, entry, -1.0)
	_add_wheels(float(meta["wheelbase"]), float(meta["car_width"]), carbon)


func _add_wings(shape: Node3D, accent: Material, carbon: Material) -> void:
	shape.add_child(Builder.box(Vector3(1.90, 0.025, 0.30), Vector3(0.0, 0.11, -2.62), accent))
	shape.add_child(Builder.box(Vector3(1.86, 0.02, 0.16), Vector3(0.0, 0.17, -2.45), carbon))
	shape.add_child(Builder.box(Vector3(1.04, 0.03, 0.30), Vector3(0.0, 0.84, 2.50), carbon))
	for side: float in [-1.0, 1.0]:
		shape.add_child(Builder.box(Vector3(0.02, 0.22, 0.42), Vector3(side * 0.95, 0.17, -2.58), accent))
		shape.add_child(Builder.box(Vector3(0.02, 0.62, 0.50), Vector3(side * 0.53, 0.70, 2.52), accent))
	_flap.position = Vector3(0.0, 0.95, 2.72)   # hinge at the rear edge
	_flap.add_child(Builder.box(Vector3(1.04, 0.02, 0.20), Vector3(0.0, 0.0, -0.10), accent))
	shape.add_child(_flap)


func _add_number(shape: Node3D, entry: Dictionary, side: float) -> void:
	var label: Label3D = Label3D.new()
	label.text = str(int(entry["number"]))
	label.font_size = 96
	label.pixel_size = 0.0032
	label.outline_size = 0
	label.double_sided = false
	label.shaded = true
	label.modulate = Builder.rgb(entry["text"])
	label.position = Vector3(side * 0.165, 0.76, 0.80)
	label.rotation.y = side * PI / 2.0
	shape.add_child(label)


func _add_wheels(wheelbase: float, car_width: float, carbon: Material) -> void:
	var rubber: StandardMaterial3D = Materials.plain(Color(0.035, 0.035, 0.037), 0.9)
	var rim: StandardMaterial3D = Materials.plain(Color(0.30, 0.30, 0.32), 0.35, 0.8)
	for front: bool in [true, false]:
		var width: float = FRONT_WIDTH_M if front else REAR_WIDTH_M
		for side: float in [-1.0, 1.0]:
			var upright: Node3D = Node3D.new()
			upright.position = Vector3(side * (car_width - width) / 2.0, WHEEL_RADIUS_M, wheelbase / (-2.0 if front else 2.0))
			var axle: Node3D = Node3D.new()
			axle.add_child(Builder.drum(WHEEL_RADIUS_M, width, rubber))
			axle.add_child(Builder.drum(0.295, width + 0.006, _wall))
			axle.add_child(Builder.drum(0.265, width + 0.012, rim))
			for spoke: int in 3:   # without them nobody would see the wheel turn
				var bar: MeshInstance3D = Builder.box(Vector3(width + 0.02, 0.50, 0.035), Vector3.ZERO, carbon)
				bar.rotation.x = PI * spoke / 3.0
				axle.add_child(bar)
			upright.add_child(axle)
			add_child(upright)
			_rolling.append(axle)
			if front:
				_steering.append(upright)


## `rate`: how fast the simulation runs against real time, so that the wheels turn to match.
func show_between(before: Packet.CarState, after: Packet.CarState, blend: float, delta: float, rate: float) -> void:
	var from: Packet.CarState = before
	if before.spawns != after.spawns or before.place.distance_to(after.place) > JUMP_M:
		from = after
	position = from.place.lerp(after.place, blend)
	rotation = Vector3(lerp_angle(from.turn.x, after.turn.x, blend), lerp_angle(from.turn.y, after.turn.y, blend),
		lerp_angle(from.turn.z, after.turn.z, blend))
	for upright: Node3D in _steering:
		upright.rotation.y = lerpf(from.steer, after.steer, blend)   # + is left in both programs
	var turned: float = lerpf(from.speed, after.speed, blend) * delta * rate / WHEEL_RADIUS_M
	for axle: Node3D in _rolling:
		axle.rotation.x = wrapf(axle.rotation.x - turned, -PI, PI)
	_wall.albedo_color = compound_color(after.compound)
	var open: bool = (after.flags & Packet.DRS) != 0
	_flap.rotation.x = move_toward(_flap.rotation.x, 0.0 if open else FLAP_CLOSED, FLAP_RATE * delta)
