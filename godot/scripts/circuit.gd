extends Node3D
## Reads a circuit written by src/f1sim/viewer/godot_export.py, which describes the file.

const Materials := preload("res://scripts/materials.gd")

const VERSION: int = 1
const PREFIX_BYTES: int = 12
const NO_SHADOW: Array[String] = ["terrain", "road", "lines", "kerbs", "start", "hills"]

var about: Dictionary = {}


## Empty if the circuit was loaded, otherwise what is wrong.
func load_file(path: String) -> String:
	var bytes: PackedByteArray = FileAccess.get_file_as_bytes(path)
	if bytes.size() < PREFIX_BYTES or bytes.slice(0, 4).get_string_from_ascii() != "F1CG":
		return "no circuit file %s" % path
	if bytes.decode_u32(4) != VERSION:
		return "%s is of another version, export it again" % path
	var start: int = PREFIX_BYTES + bytes.decode_u32(8)
	var parsed: Variant = JSON.parse_string(bytes.slice(PREFIX_BYTES, start).get_string_from_utf8())
	if not parsed is Dictionary:
		return "%s is damaged, export it again" % path
	about = parsed
	for part: Dictionary in about["parts"]:
		_add_part(part, bytes, start, path.get_base_dir())
	return ""


func _add_part(part: Dictionary, bytes: PackedByteArray, start: int, folder: String) -> void:
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = _block(part["positions"], bytes, start).to_vector3_array()
	arrays[Mesh.ARRAY_NORMAL] = _block(part["normals"], bytes, start).to_vector3_array()
	arrays[Mesh.ARRAY_COLOR] = _block(part["colors"], bytes, start).to_color_array()
	arrays[Mesh.ARRAY_INDEX] = _block(part["triangles"], bytes, start).to_int32_array()
	if part.has("uvs"):
		arrays[Mesh.ARRAY_TEX_UV] = _block(part["uvs"], bytes, start).to_vector2_array()
	var mesh: ArrayMesh = ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.surface_set_material(0, Materials.make(part["material"], folder))
	var instance: MeshInstance3D = MeshInstance3D.new()
	instance.name = part["name"]
	instance.mesh = mesh
	if part["name"] in NO_SHADOW:
		instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(instance)


func _block(where: Array, bytes: PackedByteArray, start: int) -> PackedByteArray:
	var from: int = start + int(where[0])
	return bytes.slice(from, from + int(where[1]))


## A bare plane, so that cars can be watched before their circuit has been exported.
func make_plain() -> void:
	var plane: PlaneMesh = PlaneMesh.new()
	plane.size = Vector2(12000.0, 12000.0)
	plane.material = Materials.plain(Color(0.3, 0.42, 0.22), 1.0)
	var instance: MeshInstance3D = MeshInstance3D.new()
	instance.mesh = plane
	instance.position.y = -0.1
	add_child(instance)
