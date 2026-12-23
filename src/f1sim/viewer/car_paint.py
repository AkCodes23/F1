"""The shader of the cars: paint with a clear coat, carbon, rubber, glass and lamps, and everything about a car that moves.

One mesh serves every car. What tells cars apart is given to the shader: colours, the pattern of the livery, the row of
its team on the sheet of decals, steering, turning wheels, open flap, lost nose, hot brakes, and the rain light.
"""
from __future__ import annotations

from functools import lru_cache

from panda3d.core import Shader

from . import car_body as made_of
from . import decals
from .light_shader import with_light

_VERTEX = """#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform vec4 moving;    // steering in rad (+ left), open flap 0..1, nose lost 0..1, how blurred the wheels are 0..1
uniform vec4 turned;    // rad that each wheel has turned
uniform vec3 stretch;   // of this car against the one the mesh is for
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;
out vec3 place;         // on the car, wheels as if they stood still
out vec3 world;
out vec3 facing;
out vec3 from_eye;
flat out int material;
flat out int part;
out float open;
uniform vec4 hubs[4];   // middles of its wheels

void about_x(inout vec3 p, inout vec3 n, float a) {
    float c = cos(a), s = sin(a);
    p.yz = vec2(c * p.y - s * p.z, s * p.y + c * p.z);
    n.yz = vec2(c * n.y - s * n.z, s * n.y + c * n.z);
}
void about_y(inout vec3 p, inout vec3 n, float a) {
    float c = cos(a), s = sin(a);
    p.xz = vec2(c * p.x - s * p.z, s * p.x + c * p.z);
    n.xz = vec2(c * n.x - s * n.z, s * n.x + c * n.z);
}

void main() {
    vec3 p = p3d_Vertex.xyz, n = p3d_Normal;
    material = int(p3d_Color.r * 255.0 + 0.5);
    part = int(p3d_Color.g * 255.0 + 0.5);
    open = p3d_Color.b;
    place = p;
    int wheel = part >= 1 && part <= 4 ? part - 1 : part == 5 || part == 6 ? part - 5 : part == 10 || part == 11 ? part - 8 : -1;
    if (wheel >= 0) {
        if (part <= 4) about_x(p, n, turned[wheel]);
        if (wheel < 2) about_y(p, n, moving.x);
        p += hubs[wheel].xyz;
    } else if (part == 7) {
        p -= FLAP;
        about_x(p, n, -moving.y * OPEN);
        p += FLAP + vec3(0.0, 0.030, 0.0) * moving.y;
    } else if (part == 9) {
        p -= STEERING;
        float a = -2.2 * moving.x, c = cos(a), s = sin(a);
        p.xy = vec2(c * p.x + s * p.y, c * p.y - s * p.x);
        n.xy = vec2(c * n.x + s * n.y, c * n.y - s * n.x);
        p += STEERING;
    } else if (part == 8 && moving.z > 0.5) {
        p = vec3(0.0, 0.4, 1.7);   // gone: nothing is left of its triangles
    }
    p *= stretch;
    world = (p3d_ModelMatrix * vec4(p, 1.0)).xyz;
    facing = mat3(p3d_ModelMatrix) * n;
    from_eye = (p3d_ModelViewMatrix * vec4(p, 1.0)).xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(p, 1.0);
}
"""

_FRAGMENT = """#version 140
uniform vec4 p3d_ColorScale;
uniform mat4 p3d_ViewMatrixInverse;
uniform mat4 p3d_ModelMatrix;
uniform vec4 body_rgb;      // linear, and which pattern
uniform vec4 accent_rgb;    // linear, and 1 for the second car of a team
uniform vec4 ring_rgb;      // of the tyre compound, linear, and 1 where there is one
uniform vec4 helmet_rgb;
uniform vec4 moving;
uniform vec4 glow;          // of the front and rear brakes, of the rain light, and of the beacons: -1 the left ones .. 1 the right ones
uniform vec4 team;          // row on the sheet, rows in it, whether there are decals
uniform sampler2D sheet;
in vec3 place;
in vec3 world;
in vec3 facing;
in vec3 from_eye;
flat in int material;
flat in int part;
in float open;
out vec4 colour;

float accent_here(vec3 p, int pattern) {     // the livery: 1 where the second colour is
    float soft = 0.006;
    if (pattern == 0) return smoothstep(0.055, 0.055 - soft, abs(p.x)) * step(0.30, p.y) + step(p.z, -2.0);                        // spine
    if (pattern == 1) return smoothstep(1.55, 1.55 + soft, p.z + 0.9 * abs(p.x)) + smoothstep(-0.95, -0.95 - soft, p.z - 0.9 * (p.y - 0.5));   // nose
    if (pattern == 2) return smoothstep(0.0, soft, 0.44 - p.y + 0.12 * p.z) * step(p.z, 1.2) * step(-1.9, p.z) * 0.999;             // sweep
    if (pattern == 3) return smoothstep(-0.55, -0.55 - soft, p.z + 0.8 * (p.y - 0.4));                                            // halves
    if (pattern == 6) return smoothstep(0.022, 0.022 - soft, abs(p.y - 0.36 - 0.05 * p.z)) * step(0.6, abs(p.x)) + smoothstep(0.03, 0.03 - soft, abs(abs(p.x) - 0.32)) * step(0.72, p.y);   // the safety car's stripes
    if (pattern == 4) return step(0.5, fract((p.z + 0.5 * p.y) * 1.1)) * step(p.z, -0.3);                                         // bands
    return smoothstep(-0.95, -0.95 - soft, p.z - 0.6 * (p.y - 0.5)) + smoothstep(0.035, 0.035 - soft, abs(abs(p.x) - 0.09)) * step(0.9, p.z);   // tail
}

DECALS

float weave(vec3 p) {        // of carbon fibre, seen from close by only
    vec2 cell = vec2(p.z + p.y, p.x + p.y) * 160.0;
    float near = clamp(1.0 - fwidth(cell.x) * 1.6, 0.0, 1.0);
    return near * (step(0.5, fract((floor(cell.x) + floor(cell.y)) * 0.5)) - 0.5);
}

void main() {
    vec3 normal = normalize(facing);
    vec3 to_eye = normalize(-(mat3(p3d_ViewMatrixInverse) * from_eye));
    if (dot(normal, to_eye) < 0.0 && (material == CLOTH || material == HOLE)) normal = -normal;
    vec3 albedo = body_rgb.rgb;
    float gloss = 1.0, blur = 0.0, metal = 0.0, wide = 0.0;     // clear coat, its roughness, metallic share, sheen
    vec3 shining = vec3(0.0);
    vec3 own = normalize(transpose(mat3(p3d_ModelMatrix)) * normal);
    if (material == PAINT || material == ACCENT) {
        float second = material == ACCENT ? 1.0 : clamp(accent_here(place, int(body_rgb.w + 0.5)), 0.0, 1.0);
        albedo = mix(body_rgb.rgb, accent_rgb.rgb, second);
        bool low = body_rgb.w < 5.5 && material == PAINT && place.y < 0.235 + 0.05 * sin(place.z * 1.7) && abs(place.x) > 0.17 && place.z < 0.6;   // bare carbon saves weight
        if (low) { albedo = vec3(0.012); gloss = 0.55; blur = 0.25; }
        vec4 mark = team.z > 0.5 ? decal(place, own, second) : vec4(0.0);
        albedo = mix(albedo, mark.rgb, mark.a);
        wide = 0.35;
    } else if (material == CARBON) {
        albedo = vec3(0.016 + 0.006 * weave(place)); gloss = 0.55; blur = 0.22; wide = 0.25;
    } else if (material == TYRE) {
        float r = length(place.yz), side = smoothstep(0.985, 0.90, r / RADIUS);
        albedo = mix(vec3(0.020, 0.020, 0.021), vec3(0.0135), side);
        float around = atan(place.y, place.z);
        float ring = smoothstep(0.283, 0.287, r) * smoothstep(0.312, 0.308, r);
        float arcs = smoothstep(0.62, 0.66, abs(sin(around)));                    // two marks, one ring at speed
        float letters = smoothstep(0.268, 0.270, r) * smoothstep(0.326, 0.324, r) * step(0.35, fract(around * 7.0)) * step(abs(sin(around)), 0.42) * step(0.10, abs(sin(around * 3.5)));
        float outer = step(0.6, abs(own.x)) * (part == 1 || part == 3 ? step(own.x, 0.0) : step(0.0, own.x));
        albedo = mix(albedo, ring_rgb.rgb, outer * ring_rgb.w * mix(max(ring * arcs, 0.8 * letters), ring * 0.62 + 0.12 * step(0.268, r) * step(r, 0.326), moving.w));
        gloss = 0.16; blur = 0.5; wide = 0.5;
    } else if (material == RIM) {
        float r = length(place.yz), around = atan(place.y, place.z);
        float spokes = smoothstep(0.25, 0.45, abs(sin(around * 5.0))) * step(0.075, r) * step(r, 0.200);
        albedo = mix(vec3(0.030), vec3(0.012), mix(spokes, 0.6, moving.w));
        albedo = mix(albedo, accent_rgb.rgb * 0.8, step(0.205, r) * step(r, 0.216));
        gloss = 0.7; blur = 0.18; wide = 0.5;
        shining = vec3(1.0, 0.16, 0.02) * (part <= 2 ? glow.x : glow.y) * smoothstep(0.185, 0.21, r) * 0.7;
    } else if (material == GLOW) {
        albedo = vec3(0.03); gloss = 0.1;
        float heat = part <= 2 ? glow.x : glow.y;
        shining = mix(vec3(1.0, 0.10, 0.01), vec3(1.0, 0.45, 0.12), heat) * heat * heat * 5.0;
    } else if (material == HELMET) {
        float band = step(0.785, place.y) + step(abs(place.x), 0.022) * step(0.70, place.y);
        albedo = mix(helmet_rgb.rgb, accent_rgb.rgb, clamp(band, 0.0, 1.0)); 
    } else if (material == VISOR) { albedo = vec3(0.006); gloss = 2.2; metal = 0.10; }
    else if (material == METAL) { albedo = vec3(0.22, 0.20, 0.19); metal = 0.6; gloss = 0.4; blur = 0.3; }
    else if (material == HOLE) { albedo = vec3(0.003); gloss = 0.05; }
    else if (material == CAMERA) { albedo = accent_rgb.w > 0.5 ? vec3(0.75, 0.78, 0.02) : vec3(0.010); gloss = 0.7; }   // yellow on a team's second car
    else if (material == CLOTH) { albedo = mix(vec3(0.05), body_rgb.rgb, 0.35) * 0.6; gloss = 0.05; blur = 0.5; }
    else if (material == RAIN_LIGHT || material == TAIL_LED) { albedo = vec3(0.10, 0.004, 0.004); shining = vec3(6.0, 0.18, 0.12) * glow.z; }
    else if (material == HEADLIGHT) { albedo = vec3(0.4); shining = vec3(3.2, 3.3, 3.6) * (0.35 + 0.65 * max(own.z, 0.0)); }
    else if (material == BEACON) { albedo = vec3(0.30, 0.09, 0.005); shining = vec3(9.0, 3.0, 0.12) * step(0.0, glow.w * place.x) * abs(glow.w); }
    else if (material == SCREEN) { albedo = vec3(0.01); shining = vec3(0.10, 0.35, 0.45) * (0.4 + 0.6 * step(0.5, fract(place.x * 45.0))); }

    float floods = flood_at(world.xz), shade = in_sun(world, normal);
    float facing_eye = clamp(dot(normal, to_eye), 0.0, 1.0);
    vec3 light = lit(albedo * (1.0 - metal), normal, open, shade, floods);
    vec3 half_way = normalize(sun_way + to_eye);
    float ndh = max(dot(normal, half_way), 0.0), sunny = shade * floods * step(0.0, dot(normal, sun_way));
    light += sun_rgb * sunny * wide * pow(ndh, 18.0) * (albedo * 0.9 + 0.012);                                     // flakes, rubber sheen
    float fresnel = 0.04 + 0.96 * pow(1.0 - facing_eye, 5.0);
    vec3 way = reflect(-to_eye, normal);
    vec3 seen = mirrored_sky(way, blur, world) * mix(1.0, floods, flood.x);
    light += gloss * seen * (fresnel * mix(1.0, 0.45, blur * 2.0) + metal) * (0.25 + 0.75 * open);
    light += gloss * sun_rgb * sunny * pow(ndh, mix(900.0, 60.0, min(blur * 2.0, 1.0))) * mix(5.0, 0.22, min(blur * 2.0, 1.0)) * (1.0 - 0.6 * flood.x);
    light += shining;
    colour = vec4(in_haze(on_film(light) * p3d_ColorScale.rgb, length(from_eye)), 1.0);
}
"""


def _vector(values) -> str:
    return "vec3(" + ", ".join(f"{v:.4f}" for v in values) + ")"


def _filled(source: str) -> str:
    names = ("PAINT", "ACCENT", "CARBON", "TYRE", "RIM", "HELMET", "VISOR", "METAL", "RAIN_LIGHT", "HOLE", "GLOW", "CAMERA", "CLOTH", "TAIL_LED", "SCREEN", "HEADLIGHT", "BEACON")
    defines = "".join(f"#define {name} {getattr(made_of, name)}\n" for name in names)
    first, rest = source.split("\n", 1)
    rest = (rest.replace("FLAP", _vector(made_of.FLAP_AT))
            .replace("STEERING", _vector(made_of.STEERING_AT)).replace("OPEN", f"{FLAP_OPENS_RAD:.4f}")
            .replace("RADIUS", f"{made_of.WHEEL_RADIUS_M:.4f}").replace("DECALS", decals.shader_source()))
    return first + "\n" + defines + rest


FLAP_OPENS_RAD = 0.56   # so that the gap at its front edge is near the 85 mm that art. 3.10.10 allows [R]


@lru_cache(maxsize=1)
def car_shader() -> Shader:
    return Shader.make(Shader.SL_GLSL, vertex=_filled(_VERTEX), fragment=with_light(_filled(_FRAGMENT)))
