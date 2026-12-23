"""GLSL that everything in the picture shares: light, shadow, floodlights, reflected sky, haze and the camera's response.

The values come from look.py through `inputs`, set once on the whole scene; rain.py changes some of them.
"""
from __future__ import annotations

LIGHT = """
uniform vec3 sun_way;        // towards the light that throws shadows
uniform vec3 sun_rgb;
uniform vec3 sky_rgb;
uniform vec3 bounce_rgb;
uniform vec3 zenith_rgb;     // of the sky as it is seen in paint, linear
uniform vec3 horizon_rgb;
uniform vec4 flood;          // share of floodlight, exposure, 1 / metres between masts, seconds
uniform sampler2D flood_map; // how much of it reaches a place
uniform vec4 flood_place;    // corner of the map, and 1 / its size
uniform sampler2DShadow car_shadows;
uniform vec4 shadow_x;       // world to shadow map, three rows; w: strength, step between samples
uniform vec4 shadow_y;
uniform vec4 shadow_z;
uniform vec3 shadow_at;      // middle of the map in the world
uniform sampler2DShadow far_shadows;   // of trees, stands and walls, coarser and wider (sun_map.py)
uniform vec4 far_x;
uniform vec4 far_y;
uniform vec4 far_z;
uniform vec3 far_at;
uniform vec4 detail;         // of the quality setting: 0 low, 1 medium, 2 high; the rest is free
uniform vec4 fog_color;
uniform float fog_end;

float flood_at(vec2 place) {
    if (flood.x <= 0.0) return 1.0;
    return texture(flood_map, (place - flood_place.xy) * flood_place.zw).r;
}

float four_taps(sampler2DShadow map, vec3 at, float step_) {
    return 0.25 * (texture(map, at + vec3(-step_, -step_, 0.0)) + texture(map, at + vec3(step_, -step_, 0.0))
                 + texture(map, at + vec3(-step_, step_, 0.0)) + texture(map, at + vec3(step_, step_, 0.0)));
}

float in_sun(vec3 world, vec3 normal) {   // 0 in the shadow of a car, a tree or a stand
    if (detail.x < 0.5) return 1.0;
    float open = 1.0;
    vec3 from = world + normal * 0.035 - shadow_at;
    vec3 at = vec3(dot(shadow_x.xyz, from), dot(shadow_y.xyz, from), dot(shadow_z.xyz, from)) * 0.5 + 0.5;
    if (all(greaterThan(at, vec3(0.002))) && all(lessThan(at, vec3(0.998))))
        open = 1.0 - shadow_x.w * (1.0 - four_taps(car_shadows, at, shadow_y.w));
    if (far_x.w > 0.0) {
        from = world + normal * 0.30 + sun_way * 0.35 - far_at;
        at = vec3(dot(far_x.xyz, from), dot(far_y.xyz, from), dot(far_z.xyz, from)) * 0.5 + 0.5;
        vec2 rim = smoothstep(vec2(0.0), vec2(0.06), at.xy) * smoothstep(vec2(1.0), vec2(0.94), at.xy);
        if (at.z > 0.0 && at.z < 1.0) open *= 1.0 - far_x.w * rim.x * rim.y * (1.0 - four_taps(far_shadows, at, far_y.w));
    }
    return open;
}

vec3 from_sky(vec3 normal) { return mix(bounce_rgb, sky_rgb, 0.5 + 0.5 * normal.y); }

vec3 lit(vec3 albedo, vec3 normal, float open, float shade, float floods) {
    vec3 direct = sun_rgb * max(dot(normal, sun_way), 0.0) * shade;
    // floodlights stand on both sides, so what faces away from one is lit by others
    direct = mix(direct, sun_rgb * (0.35 + 0.40 * max(normal.y, 0.0) + 0.25 * max(dot(normal, sun_way), 0.0)) * (0.45 + 0.55 * shade), flood.x);
    return albedo * (direct * floods + from_sky(normal) * open);
}

vec3 mirrored_sky(vec3 way, float blur, vec3 world) {   // what polished paint shows
    float up = way.y;
    vec3 seen = mix(horizon_rgb, zenith_rgb, pow(clamp(up, 0.0, 1.0), 0.55));
    seen = mix(seen, horizon_rgb * 0.28 + bounce_rgb * 0.25, smoothstep(0.16 + blur, 0.02 - blur, up) * smoothstep(-0.10 - blur, 0.02, up));  // trees, stands
    seen = mix(seen, bounce_rgb * 0.8 + 0.035 * sun_rgb, smoothstep(0.02 + blur, -0.12 - blur, up));                                      // the road
    if (flood.x > 0.0) {   // rows of lamps along both sides
        vec2 across = way.xz / max(up, 0.05) * 14.0 + world.xz;
        vec2 cell = abs(fract(across * 0.045) - 0.5);
        float lamp = smoothstep(0.17 + 0.3 * blur, 0.02, cell.x) * smoothstep(0.42, 0.20, cell.y) * smoothstep(0.18, 0.34, up) * smoothstep(0.96, 0.75, up);
        seen += flood.x * lamp * vec3(2.6, 2.7, 2.8);
    }
    return seen;
}

vec3 shoulder(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

vec3 on_film(vec3 light) {   // exposure and the shoulder of a camera, to screen colours
    vec3 x = light * flood.y * 0.66;
    float most = max(max(x.r, x.g), max(x.b, 1e-5));
    vec3 hue = x / most * shoulder(vec3(most)).r;      // keeps a red a red, where three separate curves make it pink
    x = mix(shoulder(x), hue, 0.6);
    x = pow(x, vec3(1.0 / 2.2));
    return clamp(mix(vec3(dot(x, vec3(0.30, 0.59, 0.11))), x, 1.12), 0.0, 1.0);
}

vec3 in_haze(vec3 colour, float far) {
    float thin = clamp(far / fog_end, 0.0, 1.0);
    return mix(colour, fog_color.rgb, (1.0 - exp(-2.3 * thin)) * mix(1.0, 1.11, thin) * fog_color.a);
}
"""


def with_light(source: str) -> str:
    """The shared part after the first line of `source`, which names the version."""
    first, rest = source.split("\n", 1)
    return first + "\n" + LIGHT + rest
