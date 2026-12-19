extends Node3D
## Sun, sky, haze and how much of the graphics card they may use.

const HAZE_FROM_M: float = 300.0
const HAZE_TO_M: float = 9000.0
const NAMES: Array[String] = ["low", "medium", "high"]
# Estimates for a laptop RTX 5050 at 1600 x 900, not measured. Start at medium.
const LEVELS: Array[Dictionary] = [
	{"scale": 0.75, "msaa": Viewport.MSAA_DISABLED, "smooth": Viewport.SCREEN_SPACE_AA_FXAA, "shadow": 2048, "reach": 120.0,
		"filter": RenderingServer.SHADOW_QUALITY_SOFT_LOW, "occlusion": false, "bounce": false, "glow": false},
	{"scale": 1.0, "msaa": Viewport.MSAA_2X, "smooth": Viewport.SCREEN_SPACE_AA_DISABLED, "shadow": 4096, "reach": 250.0,
		"filter": RenderingServer.SHADOW_QUALITY_SOFT_MEDIUM, "occlusion": true, "bounce": false, "glow": true},
	{"scale": 1.0, "msaa": Viewport.MSAA_4X, "smooth": Viewport.SCREEN_SPACE_AA_DISABLED, "shadow": 8192, "reach": 450.0,
		"filter": RenderingServer.SHADOW_QUALITY_SOFT_HIGH, "occlusion": true, "bounce": true, "glow": true},
]

var level: int = 1

var _sun: DirectionalLight3D = DirectionalLight3D.new()
var _sky: ProceduralSkyMaterial = ProceduralSkyMaterial.new()
var _environment: Environment = Environment.new()


func _ready() -> void:
	var sky: Sky = Sky.new()
	sky.sky_material = _sky
	_environment.background_mode = Environment.BG_SKY
	_environment.sky = sky
	_environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	_environment.tonemap_mode = Environment.TONE_MAPPER_AGX
	_environment.tonemap_exposure = 1.1
	_environment.fog_enabled = true
	_environment.fog_mode = Environment.FOG_MODE_DEPTH
	_environment.fog_depth_begin = HAZE_FROM_M
	_environment.fog_depth_end = HAZE_TO_M
	_environment.fog_density = 1.0
	_environment.fog_sky_affect = 0.0
	var world: WorldEnvironment = WorldEnvironment.new()
	world.environment = _environment
	add_child(world)
	_sun.shadow_enabled = true
	_sun.light_energy = 1.3
	_sun.light_color = Color(1.0, 0.96, 0.89)
	_sun.light_angular_distance = 0.5
	_sun.directional_shadow_blend_splits = true
	add_child(_sun)
	suit({"horizon": [0.80, 0.87, 0.93], "zenith": [0.22, 0.45, 0.78], "towards_sun": [0.45, 0.78, 0.43]})
	set_level(level)


## Take the colours and the sun of a circuit.
func suit(about: Dictionary) -> void:
	var horizon: Color = _color(about["horizon"])
	_sky.sky_top_color = _color(about["zenith"])
	_sky.sky_horizon_color = horizon
	_sky.ground_horizon_color = horizon
	_sky.ground_bottom_color = horizon.darkened(0.3)
	_environment.fog_light_color = horizon
	var to_sun: Array = about["towards_sun"]
	_sun.basis = Basis.looking_at(-Vector3(to_sun[0], to_sun[1], to_sun[2]))


func set_level(wanted: int) -> void:
	level = posmod(wanted, LEVELS.size())
	var now: Dictionary = LEVELS[level]
	var view: Viewport = get_viewport()
	view.scaling_3d_scale = now["scale"]
	view.msaa_3d = now["msaa"]
	view.screen_space_aa = now["smooth"]
	RenderingServer.directional_shadow_atlas_set_size(now["shadow"], true)
	RenderingServer.directional_soft_shadow_filter_set_quality(now["filter"])
	_sun.directional_shadow_max_distance = now["reach"]
	_environment.ssao_enabled = now["occlusion"]
	_environment.ssil_enabled = now["bounce"]
	_environment.glow_enabled = now["glow"]


func _color(rgb: Array) -> Color:
	return Color(rgb[0], rgb[1], rgb[2])
