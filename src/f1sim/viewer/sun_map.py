"""Shadows of all that stands still: trees, stands, walls, barriers, the gantry. A map of what the sun does not reach around
the camera, drawn again only when the camera has moved on, so that it costs next to nothing per frame.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (Camera, CullFaceAttrib, FrameBufferProperties, GraphicsOutput, GraphicsPipe, LVecBase4f, NodePath, OrthographicLens,
                          SamplerState, Shader, Texture, WindowProperties)

REACH_M = 260.0           # half the width of the map
DEEP_M = 700.0            # and half its depth
MOVE_M = 45.0             # the map is drawn again after the camera has moved this far...
AHEAD_M = 90.0            # ...and lies this far ahead of it
STRENGTH = 0.90
FIRST = -3000             # the maps are drawn before the picture that uses them, which lens.py draws at about -1000

_VERTEX = """#version 140
uniform mat4 p3d_ModelMatrix;
uniform vec4 far_x; uniform vec4 far_y; uniform vec4 far_z; uniform vec3 far_at;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 uvs;
void main() {
    vec3 from = (p3d_ModelMatrix * p3d_Vertex).xyz - far_at;
    gl_Position = vec4(dot(far_x.xyz, from), dot(far_y.xyz, from), dot(far_z.xyz, from), 1.0);
    uvs = p3d_MultiTexCoord0;
}
"""
_FRAGMENT = """#version 140
uniform sampler2D p3d_Texture0;
uniform vec4 leaves;
in vec2 uvs;
void main() { if (leaves.x > 0.5 && texture(p3d_Texture0, uvs).a < 0.42) discard; }
"""


def sun_axes(sun) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(across, up, away from the light) of a map that looks along the sun's rays."""
    away = -np.asarray(sun, float) / np.linalg.norm(sun)
    right = np.cross([0.0, 1.0, 0.0], away)
    right /= np.linalg.norm(right)
    return right, np.cross(away, right), away


def depth_map(window, name: str, size: int, sort: int) -> tuple[Texture, GraphicsOutput | None]:
    """A picture that only holds depth, and the buffer that fills it. Where the graphics card has no such buffers there are
    no sharp shadows."""
    depth = Texture(name)
    depth.setFormat(Texture.FDepthComponent)
    depth.setMinfilter(SamplerState.FT_shadow)
    depth.setMagfilter(SamplerState.FT_shadow)
    depth.setWrapU(SamplerState.WM_clamp)
    depth.setWrapV(SamplerState.WM_clamp)
    wanted = FrameBufferProperties()
    wanted.setDepthBits(24)
    wanted.setRgbColor(False)
    buffer = window.getEngine().makeOutput(window.getPipe(), name, sort, wanted, WindowProperties.size(size, size), GraphicsPipe.BFRefuseWindow,
                                           window.getGsg(), window)
    if buffer is None:
        return depth, None
    buffer.addRenderTexture(depth, GraphicsOutput.RTMBindOrCopy, GraphicsOutput.RTPDepth)
    buffer.setClearColorActive(False)
    buffer.setClearDepthActive(True)
    return depth, buffer


def look_at(buffer, root: NodePath) -> None:
    """The shader of the casters decides what is where; the lens only has to let everything through."""
    lens = OrthographicLens()
    lens.setFilmSize(2, 2)
    buffer.makeDisplayRegion().setCamera(root.attachNewNode(Camera(root.getName(), lens)))


class SunMap:
    """`scene` gets the map and its place. Keep one per circuit, and `remove` it before the next."""

    def __init__(self, window, scene: NodePath, casters, sun, size: int):
        """`casters`: (entity, whether it has a picture of leaves on it) of what throws shadows."""
        self.scene, self.drawn, self._at = scene, 0, None
        self._axes = sun_axes(sun)
        self.map, self.buffer = depth_map(window, "sun map", size, FIRST - 2)
        self.root = NodePath("sun map")
        if self.buffer is None:
            return
        self.root.setShader(Shader.make(Shader.SL_GLSL, vertex=_VERTEX, fragment=_FRAGMENT), 20)
        self.root.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullNone), 20)
        self.root.setShaderInput("leaves", LVecBase4f(0))
        for entity, leaves in casters:
            copy = entity.model.copyTo(self.root)
            copy.setMat(entity.model.getMat(scene))
            copy.setShaderInput("leaves", LVecBase4f(float(leaves), 0, 0, 0))
            from panda3d.core import OmniBoundingVolume
            for path in [copy, *copy.findAllMatches("**")]:
                path.node().setBounds(OmniBoundingVolume())
                path.node().setFinal(True)
        look_at(self.buffer, self.root)
        self.buffer.setActive(False)
        scene.setShaderInput("far_shadows", self.map)
        self._texel, self._size = 2 * REACH_M / size, size

    def show(self, place, way) -> None:
        """`place` of the camera (x, up, y) and the direction `way` that it looks in."""
        if self.buffer is None:
            return
        way = np.array([way[0], 0.0, way[2]])
        middle = np.asarray(place, float) * (1, 0, 1) + way / max(np.linalg.norm(way), 1e-6) * AHEAD_M
        if self._at is not None and np.linalg.norm(middle - self._at) < MOVE_M:
            return
        self._at = middle
        right, up, away = self._axes
        middle = middle - right * ((middle @ right) % self._texel) - up * ((middle @ up) % self._texel)
        values = {"far_x": LVecBase4f(*(right / REACH_M), STRENGTH), "far_y": LVecBase4f(*(up / REACH_M), 0.8 / self._size),
                  "far_z": LVecBase4f(*(away / DEEP_M), 0.0), "far_at": tuple(map(float, middle))}
        for path in (self.scene, self.root):
            path.setShaderInputs(**values)
        self.buffer.setOneShot(True)
        self.drawn += 1

    def remove(self) -> None:
        self.scene.setShaderInput("far_x", LVecBase4f(1, 0, 0, 0))
        self.root.removeNode()
        if self.buffer:
            self.buffer.getEngine().removeWindow(self.buffer)
            self.buffer = None
