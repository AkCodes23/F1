"""The shader of everything but the cars: road, ground, walls, stands, houses, trees. One for all, so that the graphics card
changes between them cheaply; `matter` says what a thing is made of.

Meshes here carry no normals. The shader finds the direction of a surface from how it lies on the screen.
"""
from __future__ import annotations

from ursina import Shader
from ursina.vec2 import Vec2

from .light_shader import with_light

PLAIN, GROUND, ROAD, RUBBER, HOUSE, LEAVES, LAMP, PAVED, PAINTED, CROWD = (float(k) for k in range(10))   # what `matter` begins with

_VERTEX = """#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ModelMatrix;
uniform vec2 texture_scale;
uniform vec2 texture_offset;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
in vec4 p3d_Color;
out vec2 uvs;
out vec4 tint;
out vec3 world;
out vec3 from_eye;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    uvs = p3d_MultiTexCoord0 * texture_scale + texture_offset;
    tint = p3d_Color;
    world = (p3d_ModelMatrix * p3d_Vertex).xyz;
    from_eye = (p3d_ModelViewMatrix * p3d_Vertex).xyz;
}
"""

_FRAGMENT = """#version 140
uniform sampler2D p3d_Texture0;
uniform vec4 p3d_ColorScale;
uniform mat4 p3d_ViewMatrixInverse;
uniform vec4 matter;       // what it is made of (see world_shader.py), and up to three numbers for that
in vec2 uvs;
in vec4 tint;
in vec3 world;
in vec3 from_eye;
out vec4 colour;

float dice(vec2 p) { p = fract(p * vec2(0.1031, 0.1130)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }

void main() {
    float kind = matter.x, far = length(from_eye);
    vec3 facet = mat3(p3d_ViewMatrixInverse) * normalize(cross(dFdx(from_eye), dFdy(from_eye)));
    vec3 to_eye = normalize(-(mat3(p3d_ViewMatrixInverse) * from_eye));
    if (dot(facet, to_eye) < 0.0) facet = -facet;
    vec4 seen = texture(p3d_Texture0, uvs);
    vec4 own = tint * vec4(1.0, 1.0, 1.0, p3d_ColorScale.a);
    vec3 albedo, normal = facet, shining = vec3(0.0);
    float alpha = own.a, open = 1.0, gloss = 0.0, tight = 30.0;
    vec3 up = vec3(0.0, 1.0, 0.0);

    if (kind == 1.0) {            // ground: grass where the colour says so, else sand or gravel
        float grass = smoothstep(0.30, 0.38, (own.g - own.b) / max(own.g, 0.01)), grey = smoothstep(0.10, 0.04, max(own.r, own.g) - own.b);
        vec3 fine = texture(p3d_Texture0, world.xz / 2.6).rgb, wide = texture(p3d_Texture0, world.zx / 17.0).rgb, huge = texture(p3d_Texture0, world.xz / 143.0).rgb;
        float near = exp(-far / 60.0);
        float blades = mix(0.5, fine.r, near) * 0.75 + wide.r * 0.35 + huge.b * 0.35;
        float stones = mix(0.5, fine.g, near) * 0.9 + wide.b * 0.25 + huge.b * 0.25;
        albedo = pow(own.rgb, vec3(2.2)) * mix(0.35 + 1.0 * stones, 0.18 + 1.15 * blades, grass);
        albedo = mix(albedo, mix(vec3(dot(albedo, vec3(0.30, 0.59, 0.11))), albedo, 0.58) * vec3(0.86, 0.80, 0.66), grass);
        albedo = mix(albedo, albedo * vec3(1.35, 1.12, 0.75), grass * smoothstep(0.52, 0.80, huge.b) * 0.6);    // dry patches
        if (grey > 0.5) albedo = pow(own.rgb * vec3(1.02, 1.0, 0.97), vec3(2.2)) * (0.34 + 0.30 * mix(0.5, fine.r, near) + 0.22 * wide.b + 0.10 * huge.g);  // painted or bare asphalt
        normal = normalize(mix(facet, up, 0.55) + vec3(fine.r - 0.5, 0.0, fine.g - 0.5) * (0.5 * near * (1.0 - grey)));
        gloss = 0.012 * grass + 0.02 * grey; tight = 6.0;
    } else if (kind == 2.0 || kind == 7.0) {     // road
        vec3 fine = texture(p3d_Texture0, world.xz / 1.9).rgb, wide = texture(p3d_Texture0, world.zx / 23.0).rgb;
        float near = exp(-far / 28.0);
        float tone = 0.86 + 0.75 * near * (fine.r - 0.5) + 0.34 * (wide.g - 0.5) + 0.22 * (texture(p3d_Texture0, world.xz / 210.0).g - 0.5);
        if (kind == 2.0) {
            float line = exp(-pow((uvs.x - 0.36) / 0.10, 2.0)) + exp(-pow((uvs.x - 0.64) / 0.10, 2.0));
            tone *= 1.0 - 0.16 * line;                                        // where most tyres run
            float seam = smoothstep(0.0016, 0.0004, abs(uvs.x - 0.5));         // between two lanes of the paver
            float strip = dice(vec2(floor(uvs.y / 9.0), floor(uvs.x * 2.0)));
            tone *= 1.0 - 0.35 * seam * near; tone *= 0.965 + 0.07 * strip;
            tone *= 1.0 - 0.30 * near * smoothstep(0.80, 0.95, wide.b);         // filled cracks
        }
        albedo = pow(own.rgb * vec3(0.350, 0.347, 0.345), vec3(2.2)) * tone;
        normal = normalize(mix(facet, up, 0.5) + vec3(fine.r - 0.5, 0.0, fine.b - 0.5) * 0.22 * near);
        gloss = 0.045; tight = 9.0;
    } else if (kind == 3.0) {     // rubber: a soft edge on both sides, streaks along the way
        float edge = 1.0 - pow(abs(uvs.x * 2.0 - 1.0), 2.2);
        float streaks = texture(p3d_Texture0, vec2(uvs.x * 0.9, uvs.y * 0.02)).r;
        albedo = vec3(0.012); alpha = matter.y * edge * (0.55 + 0.8 * streaks); normal = up; gloss = 0.05; tight = 14.0;
    } else if (kind == 4.0) {     // house fronts
        float glass = smoothstep(0.03, 0.10, seen.b - seen.r);
        vec2 room = floor(uvs * 4.0) + floor(own.rg * 97.0);
        albedo = pow(own.rgb * seen.rgb, vec3(2.2)) * mix(1.0, 0.45, glass);
        float mirror = 0.06 + 0.7 * pow(1.0 - max(dot(facet, to_eye), 0.0), 4.0);
        shining = glass * mirrored_sky(reflect(-to_eye, facet), 0.05, world) * mirror * (1.0 - flood.x);
        float lit_room = step(1.0 - 0.42 * flood.x, dice(room)) * (0.35 + 0.65 * dice(room + 3.7));
        shining += glass * lit_room * mix(vec3(1.0, 0.72, 0.40), vec3(0.75, 0.88, 1.0), step(0.62, dice(room + 9.1))) * 0.62;
    } else if (kind == 5.0) {     // leaves: cards with a picture of a tree
        alpha *= seen.a;
        if (alpha < 0.42) discard;
        alpha = 1.0; albedo = pow(seen.rgb, vec3(2.2)) * pow(own.rgb, vec3(2.2)) * 1.6;
        albedo = mix(vec3(dot(albedo, vec3(0.30, 0.59, 0.11))), albedo, 0.66) * vec3(0.92, 0.84, 0.74);
        normal = normalize(vec3(to_eye.x * 0.5, 0.75, to_eye.z * 0.5)); open = 0.55 + 0.45 * uvs.y;
        shining = albedo * sun_rgb * (1.0 - flood.x) * 0.22 * pow(max(dot(-to_eye, sun_way), 0.0), 3.0);   // sun through the crown
    } else if (kind == 8.0) {     // paint on the road, and kerbs: worn, dusty, black where tyres cross it
        vec3 fine = texture(p3d_Texture0, world.xz / 1.7).rgb, wide = texture(p3d_Texture0, world.zx / 11.0).rgb;
        float near = exp(-far / 45.0);
        albedo = pow(own.rgb, vec3(2.2)) * (0.80 + 0.45 * near * (fine.g - 0.5) + 0.25 * (wide.b - 0.5));
        albedo = mix(albedo, vec3(0.030), 0.62 * matter.y * smoothstep(0.42, 1.0, 0.45 * wide.r + 0.65 * wide.b + 0.10 * fine.r));
        gloss = 0.05; tight = 20.0;
    } else if (kind == 9.0) {     // people, with nothing between their heads
        alpha *= seen.a;
        if (alpha < 0.45) discard;
        alpha = 1.0; albedo = pow(seen.rgb, vec3(2.2)); normal = normalize(vec3(to_eye.x * 0.6, 0.55, to_eye.z * 0.6)); open = 0.75;
    } else if (kind == 6.0) {     // lamps and light panels shine by themselves
        albedo = vec3(0.0); shining = pow(own.rgb, vec3(2.2)) * matter.y;
    } else {
        albedo = pow(own.rgb * seen.rgb, vec3(2.2)); alpha *= seen.a; gloss = 0.02; tight = 24.0;
    }

    float floods = flood_at(world.xz), shade = 1.0;
    if (far < 420.0) shade = in_sun(world, normal);
    vec3 light = lit(albedo, normal, open, shade, floods) + shining;
    if (gloss > 0.0) {            // a low sun and lamps make even dry asphalt shine
        vec3 half_way = normalize(sun_way + to_eye);
        float grazing = pow(1.0 - max(dot(normal, to_eye), 0.0), 5.0);
        light += gloss * sun_rgb * shade * floods * pow(max(dot(normal, half_way), 0.0), tight) * (1.0 + 7.0 * grazing) * step(0.0, dot(normal, sun_way));
        light += gloss * 1.6 * grazing * mix(horizon_rgb, sun_rgb * 0.3 * floods, flood.x);
    }
    colour = vec4(in_haze(on_film(light) * p3d_ColorScale.rgb, far), alpha);
}
"""

world_shader = Shader(name="world_shader", language=Shader.GLSL, vertex=_VERTEX, fragment=with_light(_FRAGMENT))
world_shader.default_input = {"texture_scale": Vec2(1, 1), "texture_offset": Vec2(0, 0), "matter": (0.0, 0.0, 0.0, 0.0)}

_SKY_VERTEX = """#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec3 middle;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec3 way;
out vec2 uvs;
void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; way = p3d_Vertex.xyz - middle; uvs = p3d_MultiTexCoord0; }
"""
_SKY_FRAGMENT = """#version 140
uniform sampler2D p3d_Texture0;
uniform vec3 sun_way;
uniform vec3 sun_rgb;
uniform vec4 flood;
uniform vec4 fog_color;
in vec3 way;
in vec2 uvs;
out vec4 colour;
float dice(vec2 p) { p = fract(p * vec2(0.1031, 0.1130)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }
void main() {
    vec3 to = normalize(way);
    vec3 seen = texture(p3d_Texture0, uvs).rgb;
    float near = max(dot(to, sun_way), 0.0), day = 1.0 - smoothstep(0.6, 1.0, flood.x);
    vec3 warm = sun_rgb / max(sun_rgb.r, 0.01);
    seen += day * warm * (0.30 * pow(near, 14.0) + 0.45 * pow(near, 160.0)) * (1.0 - seen);
    seen = mix(seen, vec3(1.0, 0.99, 0.94), day * smoothstep(0.99988, 0.99995, near));
    vec2 cell = floor(uvs * vec2(900.0, 260.0));
    seen += step(0.9988, dice(cell)) * flood.x * (1.0 - day) * smoothstep(0.22, 0.6, to.y) * 0.45 * dice(cell + 5.0);   // the few stars one sees
    colour = vec4(seen, 1.0);
}
"""

sky_shader = Shader(name="sky_shader", language=Shader.GLSL, vertex=_SKY_VERTEX, fragment=_SKY_FRAGMENT)
sky_shader.default_input = {}
