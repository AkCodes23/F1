"""Shadows of the cars: a map of what the sun does not reach near the camera, and soft dark patches under every car.

Both take one thing to draw for the whole field: a coarse car, or a rectangle, for each car in one mesh, which the
shader puts in place. So shadows fall on the road, on kerbs and walls, on other cars and on the car itself.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (ColorBlendAttrib, FrameBufferProperties, GeomNode, GeomTriangles, GraphicsOutput, GraphicsPipe, NodePath,
                          OmniBoundingVolume, PTA_LVecBase4f, SamplerState, Shader, Texture, WindowProperties)

from .widgets import make_geom

SHADOW_SIZE = 2048
REACH_M = 34.0            # half the width of the map
DEEP_M = 60.0             # and half its depth
STRENGTH = 0.93
PATCH = (128, 64)         # points of the soft patch, along and across
PATCH_M = (3.6, 1.55)     # half its size
SOFT = 0.80               # how dark it gets where the car touches the road

_PLACES = """
uniform vec4 places[CARS];   // x, height, y of each car, and whether it is drawn
uniform vec4 ways[CARS];     // direction it points, and its lean
vec3 on_car(int car, vec3 p) {
    vec3 ahead = normalize(ways[car].xyz);
    vec3 right = normalize(vec3(ahead.z, -ways[car].w, -ahead.x));
    return places[car].xyz + right * p.x + cross(ahead, right) * p.y + ahead * p.z;
}
"""
_MAP_VERTEX = "#version 130\n" + _PLACES + """
uniform vec4 shadow_x; uniform vec4 shadow_y; uniform vec4 shadow_z; uniform vec3 shadow_at;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
void main() {
    int car = int(p3d_Color.r * 255.0 + 0.5);
    vec3 from = on_car(car, p3d_Vertex.xyz) - shadow_at;
    gl_Position = places[car].w > 0.5 ? vec4(dot(shadow_x.xyz, from), dot(shadow_y.xyz, from), dot(shadow_z.xyz, from), 1.0) : vec4(0.0, 0.0, 9.0, 1.0);
}
"""
_MAP_FRAGMENT = "#version 130\nvoid main() {}\n"
_PATCH_VERTEX = "#version 130\n" + _PLACES + """
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
out vec2 share;
out float far;
void main() {
    int car = int(p3d_Color.r * 255.0 + 0.5);
    share = p3d_Color.gb;
    vec4 at = vec4(on_car(car, p3d_Vertex.xyz), 1.0);
    far = length((p3d_ModelViewMatrix * at).xyz);
    gl_Position = places[car].w >= 0.0 ? p3d_ModelViewProjectionMatrix * at : vec4(0.0, 0.0, 9.0, 1.0);
}
"""
_PATCH_FRAGMENT = """#version 130
uniform sampler2D patch;
uniform float fog_end;
uniform vec4 flood;
in vec2 share;
in float far;
out vec4 colour;
void main() {
    float dark = texture(patch, share).r * SOFT * exp(-2.3 * far / fog_end);
    colour = vec4(vec3(1.0 - dark * mix(1.0, 0.85, flood.x)), 1.0);
}
"""


class CarShadows:
    """`path` holds the soft patches and belongs under the scene; the map is drawn into a buffer of its own."""

    def __init__(self, window: GraphicsOutput, parent: NodePath, cars: int, solid, stretch, sun_way):
        """`solid`: (vertices, triangles) of a coarse car. `stretch`: of the drawn cars against it."""
        self.cars = cars
        self.map, self.buffer = _depth_buffer(window)
        self._places, self._ways = (PTA_LVecBase4f.emptyArray(cars) for _ in range(2))
        vertices, triangles = np.asarray(solid[0]) * stretch, np.asarray(solid[1])
        self.root = NodePath("shadow casters")
        node = GeomNode("casters")
        node.addGeom(_repeated(vertices, np.zeros((len(vertices), 2)), triangles, cars))
        self._caster = _everywhere(self.root.attachNewNode(node))
        self._caster.setShader(Shader.make(Shader.SL_GLSL, vertex=_MAP_VERTEX.replace("CARS", str(cars)), fragment=_MAP_FRAGMENT))
        self._caster.setTwoSided(True)
        self.path = self._patches(parent, vertices, triangles)
        self._axes = _axes(np.asarray(sun_way, float))
        if self.buffer:
            _look_at(self.buffer, self.root)
        for path in (self._caster, self.path):
            path.setShaderInputs(places=self._places, ways=self._ways)

    def _patches(self, parent: NodePath, vertices, triangles) -> NodePath:
        from .car_open import footprint
        dark = footprint(vertices, triangles, PATCH, PATCH_M)
        picture = Texture("under a car")
        picture.setup2dTexture(PATCH[1], PATCH[0], Texture.TUnsignedByte, Texture.FLuminance)
        picture.setRamImage((dark * 255).astype(np.uint8).tobytes())
        picture.setWrapU(SamplerState.WM_clamp)
        picture.setWrapV(SamplerState.WM_clamp)
        picture.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        long, wide = PATCH_M
        corners = np.array([(-wide, 0.035, -long), (wide, 0.035, -long), (wide, 0.035, long), (-wide, 0.035, long)])
        node = GeomNode("under the cars")
        node.addGeom(_repeated(corners, np.array([(0, 0), (1, 0), (1, 1), (0, 1.0)]), np.array([(0, 1, 2), (0, 2, 3)]), self.cars))
        path = _everywhere(parent.attachNewNode(node))
        path.setShader(Shader.make(Shader.SL_GLSL, vertex=_PATCH_VERTEX.replace("CARS", str(self.cars)),
                                   fragment=_PATCH_FRAGMENT.replace("SOFT", f"{SOFT}")), 10)
        path.setShaderInput("patch", picture)
        path.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OFbufferColor, ColorBlendAttrib.OZero))
        path.setDepthWrite(False)
        path.setDepthOffset(4)
        path.setTwoSided(True)
        path.setBin("fixed", -20)      # after the road and its paint, before water and spray
        return path

    def show(self, scene: NodePath, pose: np.ndarray, middle) -> None:
        """After the cars were placed. `middle`: the place in the world, (x, up, y), around which shadows are sharp."""
        x, y, height, heading, climb, lean = pose[:, :6].T
        near = np.hypot(x - middle[0], y - middle[2]) < REACH_M * 1.6
        _fill(self._places, np.column_stack([x, height, y, near]))
        _fill(self._ways, np.column_stack([np.cos(heading), climb, np.sin(heading), lean]))
        right, up, ahead = self._axes
        texel = 2 * REACH_M / SHADOW_SIZE      # move by whole points of the map, so that edges do not crawl
        middle = np.asarray(middle, float)
        middle = middle - right * ((middle @ right) % texel) - up * ((middle @ up) % texel)
        values = {"shadow_x": (*(right / REACH_M), STRENGTH if self.buffer else 0.0), "shadow_y": (*(up / REACH_M), 0.0),
                  "shadow_z": (*(ahead / DEEP_M), 0.0), "shadow_at": tuple(map(float, middle))}
        for path in (scene, self._caster):
            path.setShaderInputs(**values)

    def remove(self) -> None:
        self.path.removeNode()
        self.root.removeNode()
        if self.buffer:
            self.buffer.getEngine().removeWindow(self.buffer)
            self.buffer = None


def _fill(array, rows: np.ndarray) -> None:
    memoryview(array).cast("B")[:] = rows.astype("<f4").tobytes()


def _axes(sun: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(across, up, away from the light) of the map."""
    away = -sun / np.linalg.norm(sun)
    right = np.cross([0.0, 1.0, 0.0], away)
    right /= np.linalg.norm(right)
    return right, np.cross(away, right), away


def _repeated(vertices, shares, triangles, cars: int):
    """The same mesh for every car; red holds its number, green and blue a place on a picture."""
    n = len(vertices)
    colours = np.vstack([np.column_stack([np.full(n, c / 255), shares, np.ones(n)]) for c in range(cars)])
    return make_geom(np.tile(vertices, (cars, 1)), colours, np.vstack([triangles + c * n for c in range(cars)]), GeomTriangles)


def _everywhere(path: NodePath) -> NodePath:
    path.node().setBounds(OmniBoundingVolume())    # the shader moves the points: the library cannot know
    path.node().setFinal(True)
    return path


def _depth_buffer(window) -> tuple[Texture, GraphicsOutput | None]:
    """A picture that only holds depth. Where the graphics card has no such buffers there are no sharp shadows."""
    depth = Texture("car shadows")
    depth.setFormat(Texture.FDepthComponent)
    depth.setMinfilter(SamplerState.FTShadow if hasattr(SamplerState, "FTShadow") else SamplerState.FT_shadow)
    depth.setMagfilter(SamplerState.FTShadow if hasattr(SamplerState, "FTShadow") else SamplerState.FT_shadow)
    depth.setWrapU(SamplerState.WM_clamp)
    depth.setWrapV(SamplerState.WM_clamp)
    wanted = FrameBufferProperties()
    wanted.setDepthBits(24)
    wanted.setRgbColor(False)
    size = WindowProperties.size(SHADOW_SIZE, SHADOW_SIZE)
    buffer = window.getEngine().makeOutput(window.getPipe(), "car shadows", -100, wanted, size, GraphicsPipe.BFRefuseWindow, window.getGsg(), window)
    if buffer is None:
        return depth, None
    buffer.addRenderTexture(depth, GraphicsOutput.RTMBindOrCopy, GraphicsOutput.RTPDepth)
    buffer.setClearColorActive(False)
    buffer.setClearDepthActive(True)
    return depth, buffer


def _look_at(buffer, root: NodePath) -> None:
    from panda3d.core import Camera, OrthographicLens
    lens = OrthographicLens()
    lens.setFilmSize(2 * REACH_M, 2 * REACH_M)
    region = buffer.makeDisplayRegion()
    region.setCamera(root.attachNewNode(Camera("sun", lens)))
