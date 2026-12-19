shader_type spatial;
render_mode cull_disabled;

// Two colours and one of the patterns of src/f1sim/viewer/liveries.py, by place on the car in metres:
// x to the right, y up, z to the rear.
uniform vec4 body : source_color = vec4(1.0);
uniform vec4 accent : source_color = vec4(0.0, 0.0, 0.0, 1.0);
uniform int pattern = 0;

varying vec3 at;

void vertex() {
	at = VERTEX;
}

// 1 where value is above edge, softened over one pixel.
float above(float value, float edge) {
	float soft = fwidth(value) + 0.0001;
	return smoothstep(edge - soft, edge + soft, value);
}

float between(float value, float low, float high) {
	return above(value, low) * (1.0 - above(value, high));
}

float painted(vec3 p) {
	float spine = 1.0 - above(abs(p.x), 0.08);
	float nose = 1.0 - above(p.z, -1.5);
	float sweep = above(p.y + 0.35 * p.z, 0.72);
	float halves = above(p.x, 0.0);
	float bands = max(between(p.z, -1.45, -1.1), between(p.z, 0.75, 1.15));
	float tail = above(p.z, 0.9);
	if (pattern == 0) { return spine; }
	if (pattern == 1) { return nose; }
	if (pattern == 2) { return sweep; }
	if (pattern == 3) { return halves; }
	if (pattern == 4) { return bands; }
	return tail;
}

void fragment() {
	ALBEDO = mix(body.rgb, accent.rgb, painted(at));
	ROUGHNESS = 0.35;
	METALLIC = 0.1;
	CLEARCOAT = 1.0;
	CLEARCOAT_ROUGHNESS = 0.08;
}
