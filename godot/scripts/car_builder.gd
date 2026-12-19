extends RefCounted
## Shapes of a generic open-wheel car, made in code. Metres; x right, y up, z to the rear; the origin is on the
## ground under the middle of the car. Sizes are for a car 5.6 m long and 2.0 m wide.

const Materials := preload("res://scripts/materials.gd")
const LIVERY: Shader = preload("res://shaders/livery.gdshader")

const RING: int = 20
const SQUARE: float = 3.0       # 2 is an ellipse, higher is boxier
const CARBON: Color = Color(0.05, 0.05, 0.055)

# Each row is one cross-section: z, bottom, top, half width.
const HULL: Array = [
	[-2.72, 0.20, 0.32, 0.09], [-2.2, 0.18, 0.43, 0.15], [-1.5, 0.15, 0.58, 0.23], [-0.8, 0.11, 0.68, 0.33],
	[-0.3, 0.09, 0.70, 0.38], [0.4, 0.09, 0.70, 0.38], [1.1, 0.10, 0.60, 0.30], [1.8, 0.14, 0.48, 0.18], [2.4, 0.20, 0.40, 0.10]]
const SPINE: Array = [
	[0.30, 0.60, 1.00, 0.13], [0.55, 0.55, 1.00, 0.15], [1.10, 0.48, 0.86, 0.12], [1.80, 0.40, 0.64, 0.06], [2.30, 0.34, 0.48, 0.03]]
const POD: Array = [
	[-0.35, 0.26, 0.60, 0.20], [-0.1, 0.20, 0.62, 0.27], [0.5, 0.12, 0.56, 0.27], [1.1, 0.09, 0.40, 0.20], [1.6, 0.08, 0.26, 0.10]]
const POD_SIDE_M: float = 0.52


static func livery(entry: Dictionary) -> ShaderMaterial:
	var material: ShaderMaterial = ShaderMaterial.new()
	material.shader = LIVERY
	material.set_shader_parameter("body", rgb(entry["body"]))
	material.set_shader_parameter("accent", rgb(entry["accent"]))
	material.set_shader_parameter("pattern", int(entry["pattern"]))
	return material


static func rgb(values: Array) -> Color:
	return Color(float(values[0]) / 255.0, float(values[1]) / 255.0, float(values[2]) / 255.0)


## Painted bodywork as one mesh.
static func body(paint: Material) -> MeshInstance3D:
	var skin: SurfaceTool = SurfaceTool.new()
	skin.begin(Mesh.PRIMITIVE_TRIANGLES)
	_loft(skin, HULL, 0.0)
	_loft(skin, SPINE, 0.0)
	_loft(skin, POD, POD_SIDE_M)
	_loft(skin, POD, -POD_SIDE_M)
	skin.generate_normals()
	return _instance(skin.commit(), paint)


static func box(size: Vector3, place: Vector3, material: Material) -> MeshInstance3D:
	var mesh: BoxMesh = BoxMesh.new()
	mesh.size = size
	var made: MeshInstance3D = _instance(mesh, material)
	made.position = place
	return made


## A disc or drum whose axis runs across the car.
static func drum(radius: float, width: float, material: Material) -> MeshInstance3D:
	var mesh: CylinderMesh = CylinderMesh.new()
	mesh.top_radius = radius
	mesh.bottom_radius = radius
	mesh.height = width
	mesh.radial_segments = 40
	var made: MeshInstance3D = _instance(mesh, material)
	made.rotation.z = PI / 2.0
	return made


static func halo(material: Material) -> MeshInstance3D:
	var mesh: TorusMesh = TorusMesh.new()
	mesh.inner_radius = 0.30
	mesh.outer_radius = 0.36
	var made: MeshInstance3D = _instance(mesh, material)
	made.position = Vector3(0.0, 0.86, -0.08)
	made.scale = Vector3(0.9, 1.0, 1.35)
	return made


static func helmet(material: Material) -> MeshInstance3D:
	var mesh: SphereMesh = SphereMesh.new()
	mesh.radius = 0.14
	mesh.height = 0.28
	var made: MeshInstance3D = _instance(mesh, material)
	made.position = Vector3(0.0, 0.80, 0.08)
	return made


static func _instance(mesh: Mesh, material: Material) -> MeshInstance3D:
	var made: MeshInstance3D = MeshInstance3D.new()
	made.mesh = mesh
	made.material_override = material
	return made


## A smooth skin over cross-sections from front to rear, closed at both ends.
static func _loft(skin: SurfaceTool, sections: Array, side: float) -> void:
	var rings: Array[PackedVector3Array] = []
	for section: Array in sections:
		rings.append(_ring(section, side))
	skin.set_smooth_group(0)
	for k: int in rings.size() - 1:
		for i: int in RING:
			var j: int = (i + 1) % RING
			_triangle(skin, rings[k][i], rings[k + 1][i], rings[k][j])
			_triangle(skin, rings[k][j], rings[k + 1][i], rings[k + 1][j])
	skin.set_smooth_group(-1)
	_cap(skin, rings[0], false)
	_cap(skin, rings[rings.size() - 1], true)


static func _ring(section: Array, side: float) -> PackedVector3Array:
	var points: PackedVector3Array = PackedVector3Array()
	var middle: float = (float(section[1]) + float(section[2])) / 2.0
	var half: float = (float(section[2]) - float(section[1])) / 2.0
	for i: int in RING:
		var a: float = TAU * i / RING
		points.append(Vector3(side + float(section[3]) * _rounded(cos(a)), middle + half * _rounded(sin(a)), float(section[0])))
	return points


static func _rounded(value: float) -> float:
	return signf(value) * pow(absf(value), 2.0 / SQUARE)


static func _cap(skin: SurfaceTool, ring: PackedVector3Array, rear: bool) -> void:
	var centre: Vector3 = Vector3.ZERO
	for point: Vector3 in ring:
		centre += point / ring.size()
	for i: int in RING:
		var j: int = (i + 1) % RING
		if rear:
			_triangle(skin, centre, ring[j], ring[i])
		else:
			_triangle(skin, centre, ring[i], ring[j])


static func _triangle(skin: SurfaceTool, a: Vector3, b: Vector3, c: Vector3) -> void:
	skin.add_vertex(a)
	skin.add_vertex(b)
	skin.add_vertex(c)
