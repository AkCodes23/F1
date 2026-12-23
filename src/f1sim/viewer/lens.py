"""The last pass over the picture, as a television camera sees it: light spills over from lamps and bright paint, and the
corners are a little darker. The scene is drawn into a buffer with anti-aliasing first; panels and text are not touched.
"""
from __future__ import annotations

from direct.filter.FilterManager import FilterManager
from panda3d.core import FrameBufferProperties, LVecBase4f, SamplerState, Shader, Texture

SPILL_DAY, SPILL_NIGHT = 0.10, 0.62      # how much light spills over [E]
CORNERS = 0.16                           # how much darker the corners are [E]

_VERTEX = """#version 140
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 at;
void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; at = p3d_MultiTexCoord0; }
"""
_BRIGHT = """#version 140
uniform sampler2D picture;
uniform vec4 spill;
in vec2 at;
out vec4 colour;
void main() {
    vec2 step_ = 1.0 / vec2(textureSize(picture, 0));
    vec3 seen = 0.25 * (texture(picture, at + step_ * vec2(-1, -1)).rgb + texture(picture, at + step_ * vec2(1, -1)).rgb
                      + texture(picture, at + step_ * vec2(-1, 1)).rgb + texture(picture, at + step_ * vec2(1, 1)).rgb);
    float most = max(seen.r, max(seen.g, seen.b));
    colour = vec4(seen * smoothstep(spill.y, 1.0, most), 1.0);
}
"""
_BLUR = """#version 140
uniform sampler2D picture;
uniform vec4 way;
in vec2 at;
out vec4 colour;
void main() {
    vec2 step_ = way.xy / vec2(textureSize(picture, 0));
    vec3 sum = texture(picture, at).rgb * 0.20;
    sum += (texture(picture, at + step_ * 1.4).rgb + texture(picture, at - step_ * 1.4).rgb) * 0.17;
    sum += (texture(picture, at + step_ * 3.3).rgb + texture(picture, at - step_ * 3.3).rgb) * 0.12;
    sum += (texture(picture, at + step_ * 5.6).rgb + texture(picture, at - step_ * 5.6).rgb) * 0.07;
    sum += (texture(picture, at + step_ * 8.6).rgb + texture(picture, at - step_ * 8.6).rgb) * 0.04;
    colour = vec4(sum, 1.0);
}
"""
_LAST = """#version 140
uniform sampler2D picture;
uniform sampler2D spilled;
uniform vec4 spill;
in vec2 at;
out vec4 colour;
void main() {
    vec3 seen = texture(picture, at).rgb, extra = texture(spilled, at).rgb * spill.x;
    seen = 1.0 - (1.0 - seen) * (1.0 - clamp(extra, 0.0, 1.0));
    vec2 off = at - 0.5;
    seen *= 1.0 - CORNERS * smoothstep(0.10, 0.62, dot(off, off) * 1.6);
    float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    colour = vec4(seen + (grain - 0.5) / 255.0, 1.0);      // no steps in a dark sky
}
"""


def _picture(name: str) -> Texture:
    made = Texture(name)
    made.setWrapU(SamplerState.WM_clamp)
    made.setWrapV(SamplerState.WM_clamp)
    made.setMinfilter(SamplerState.FT_linear)
    made.setMagfilter(SamplerState.FT_linear)
    return made


def _shader(fragment: str) -> Shader:
    return Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=fragment.replace("CORNERS", f"{CORNERS}"))


class Lens:
    """`works` is False where the graphics card cannot draw into a buffer: then the picture stays as it was."""

    def __init__(self, app, samples: int):
        self.manager = FilterManager(app.win, app.cam)
        scene_picture, wanted = _picture("scene"), FrameBufferProperties()
        wanted.setRgbaBits(8, 8, 8, 8)
        wanted.setDepthBits(24)
        wanted.setMultisamples(samples)
        self._last = self.manager.renderSceneInto(colortex=scene_picture, fbprops=wanted)
        self.works = self._last is not None
        if not self.works:
            self.manager.cleanup()
            return
        self._bright = self._pass("bright", _BRIGHT, scene_picture)
        across = self._pass("across", _BLUR, self._bright[1], (1, 0, 0, 0))
        self._spilled = self._pass("up", _BLUR, across[1], (0, 1, 0, 0))
        self._last.setShader(_shader(_LAST))
        self._last.setShaderInputs(picture=scene_picture, spilled=self._spilled[1])
        self.light(False)

    def _pass(self, name: str, fragment: str, source: Texture, way=None):
        made = _picture(name)
        quad = self.manager.renderQuadInto(name, div=4, colortex=made)
        quad.setShader(_shader(fragment))
        quad.setShaderInput("picture", source)
        if way:
            quad.setShaderInput("way", LVecBase4f(*way))
        return quad, made

    def light(self, night: bool) -> None:
        if self.works:
            value = LVecBase4f(SPILL_NIGHT, 0.72, 0, 0) if night else LVecBase4f(SPILL_DAY, 0.90, 0, 0)
            for quad in (self._bright[0], self._last):
                quad.setShaderInput("spill", value)

    def remove(self) -> None:
        if self.works:
            self.manager.cleanup()
            self.works = False
