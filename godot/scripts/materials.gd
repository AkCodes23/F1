extends RefCounted
## One material for each kind of surface named in a circuit file. Colours come from the file, vertex by vertex.

const ROUGHNESS: Dictionary = {"asphalt": 0.88, "ground": 1.0, "paint": 0.6, "solid": 0.8, "facade": 0.45, "hills": 1.0}


static func make(kind: String, folder: String) -> StandardMaterial3D:
	var material: StandardMaterial3D = StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.vertex_color_is_srgb = true
	material.roughness = ROUGHNESS.get(kind, 0.8)
	material.metallic_specular = 0.3
	if kind in ["solid", "facade", "hills"]:  # their triangles come in mixed order
		material.cull_mode = BaseMaterial3D.CULL_DISABLED
	if kind == "hills":  # painted with their haze already
		material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		material.disable_fog = true
	if kind in ["asphalt", "ground", "facade"]:
		_add_picture(material, kind, folder)
	return material


static func _add_picture(material: StandardMaterial3D, kind: String, folder: String) -> void:
	var path: String = folder.path_join(kind + ".png")
	var image: Image = Image.load_from_file(path) if FileAccess.file_exists(path) else null
	if image == null or image.is_empty():
		if kind == "asphalt":
			material.albedo_color = Color(0.33, 0.33, 0.34)  # its vertex colours are white, the picture has the grey
		return
	image.generate_mipmaps()
	material.albedo_texture = ImageTexture.create_from_image(image)
	material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC


static func plain(color: Color, roughness: float = 0.5, metallic: float = 0.0) -> StandardMaterial3D:
	var material: StandardMaterial3D = StandardMaterial3D.new()
	material.albedo_color = color
	material.roughness = roughness
	material.metallic = metallic
	return material
