"""Flat drawing on top of the picture, in dp (see style.py), with y downwards. Plain panda3d nodes: ursina looks at
every one of its entities in every frame, which a screen full of text would feel.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import numpy as np
from panda3d.core import (DynamicTextFont, Filename, Geom, GeomLines, GeomNode, GeomTriangles, GeomVertexData,
                          GeomVertexFormat, NodePath, RenderModeAttrib, SamplerState, Shader, TextNode, TransparencyAttrib)
from ursina import Text, application, camera, window

from . import style

ALIGN = {"left": TextNode.ALeft, "center": TextNode.ACenter, "right": TextNode.ARight}
CAP_HEIGHT = 0.7         # of a capital letter, in shares of the type size
CORNER_STEPS = 5
_VERTEX = np.dtype([("at", "<f4", 3), ("colour", "u1", 4)])

# Without a shader of its own the letters come out black: their texture holds nothing but opacity
_LETTERS = ("""#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
in vec2 p3d_MultiTexCoord0;
out vec4 tint;
out vec2 at;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    tint = p3d_Color;
    at = p3d_MultiTexCoord0;
}
""", """#version 130
uniform sampler2D p3d_Texture0;
in vec4 tint;
in vec2 at;
out vec4 colour;
void main() {
    colour = vec4(tint.rgb, tint.a * texture(p3d_Texture0, at).a);
}
""")


@lru_cache(maxsize=1)
def _letter_shader() -> Shader:
    return Shader.make(Shader.SL_GLSL, vertex=_LETTERS[0], fragment=_LETTERS[1])


def screen_width() -> float:
    return style.SCREEN_H * window.aspect_ratio


@lru_cache(maxsize=None)
def _font(face: str, pixels: int) -> DynamicTextFont:
    """One per size on screen, so that letters are drawn pixel by pixel as they were meant."""
    path, inside = style.font_file(face)
    if path is None:
        path = application.internal_fonts_folder / Text.default_font
    font = DynamicTextFont(Filename.fromOsSpecific(str(path)), inside)
    font.setPixelsPerUnit(pixels)
    font.setPageSize(512, 512)
    font.setMinfilter(SamplerState.FT_linear)
    font.setMagfilter(SamplerState.FT_linear)
    return font


class Label:
    """One line of text. `y` is the middle of its capital letters. Longer than `width`, it is set smaller."""

    def __init__(self, parent: NodePath, x: float, y: float, size: float = 20, text="", tint=style.PAPER, face="text",
                 align="left", width: float = 0.0):
        self.node = TextNode("label")
        pixels = max(8, round(size * window.size[1] / style.SCREEN_H))
        self.node.setFont(_font(face, pixels))
        self.node.setAlign(ALIGN[align])
        self.path = parent.attachNewNode(self.node)
        self.path.setShader(_letter_shader())
        self.size, self.width, self.text, self.tint = size, width, None, None
        self.x, self.y, self.small = x, y, 1.0
        self.set(text, tint)

    def set(self, text: str, tint=None) -> None:
        if tint is not None and tint != self.tint:
            self.tint = tint
            self.node.setTextColor(*tint)
        if text == self.text:
            return
        self.text = text
        self.node.setText(text)
        wide = self.drawn_width_at_full_size
        self.small = min(1.0, self.width / wide) if self.width and wide > 0 else 1.0
        self.path.setScale(self.size * self.small)
        self.path.setPos(self.x, -self.y - CAP_HEIGHT / 2 * self.size * self.small, 0)

    @property
    def drawn_width_at_full_size(self) -> float:
        """Asked only of a text with letters: the library returns whatever was in memory for an empty one."""
        return self.node.getWidth() * self.size if self.text else 0.0

    @property
    def drawn_width(self) -> float:
        return self.drawn_width_at_full_size * self.small


class Shape:
    """Collects flat figures and turns them into one node."""

    def __init__(self):
        self._points, self._colours, self._faces, self._count = [], [], [], 0

    def polygon(self, points, tint) -> "Shape":
        """A convex one."""
        points = np.asarray(points, dtype=float)
        n, i = len(points), np.arange(1, len(points) - 1)
        self.add(points, np.tile(tint, (n, 1)), np.column_stack([np.zeros(n - 2, dtype=int), i, i + 1]))
        return self

    def rect(self, x, y, w, h, tint, radius: float = 0.0) -> "Shape":
        if not radius:
            return self.polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], tint)
        r, a = min(radius, w / 2, h / 2), np.linspace(0, np.pi / 2, CORNER_STEPS)
        corners = [(x + w - r, y + r, -np.pi / 2), (x + w - r, y + h - r, 0), (x + r, y + h - r, np.pi / 2), (x + r, y + r, np.pi)]
        return self.polygon([(cx + r * np.cos(t), cy + r * np.sin(t)) for cx, cy, turn in corners for t in a + turn], tint)

    def ring(self, x, y, outer, inner, tint, sides: int = 28) -> "Shape":
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        circle = np.column_stack([np.cos(a), np.sin(a)])
        i, j = np.arange(sides), (np.arange(sides) + 1) % sides
        faces = np.vstack([np.column_stack([i, j, i + sides]), np.column_stack([j, j + sides, i + sides])])
        self.add(np.vstack([circle * outer, circle * inner]) + (x, y), np.tile(tint, (2 * sides, 1)), faces)
        return self

    def arc(self, x, y, outer, inner, start: float, end: float, tint, sides: int = 16) -> "Shape":
        """A piece of a ring. Degrees clockwise from the top."""
        a = np.radians(np.linspace(start, end, sides + 1))
        circle = np.column_stack([np.sin(a), -np.cos(a)])
        i = np.arange(sides)[:, None]
        self.add(np.vstack([circle * outer, circle * inner]) + (x, y), np.tile(tint, (2 * sides + 2, 1)),
                 np.vstack([i + (0, 1, sides + 1), i + (1, sides + 2, sides + 1)]))
        return self

    def disc(self, x, y, radius, tint, sides: int = 24) -> "Shape":
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        return self.polygon(np.column_stack([x + radius * np.cos(a), y + radius * np.sin(a)]), tint)

    def add(self, points, colours, faces) -> None:
        """(N, 2) points, (N, 4) colours, and the corners of triangles."""
        self._points.append(points)
        self._colours.append(colours)
        self._faces.append(faces + self._count)
        self._count += len(points)

    def node(self, parent: NodePath, name: str = "shape") -> NodePath:
        geom = make_geom(np.vstack(self._points), np.vstack(self._colours), np.vstack(self._faces), GeomTriangles)
        node = GeomNode(name)
        node.addGeom(geom)
        return parent.attachNewNode(node)


def make_geom(points, colours, indices, kind) -> Geom:
    """From (N, 2) dp or (N, 3) points, (N, 4) colours 0..1, and the corners of triangles or ends of lines."""
    rows = np.zeros(len(points), dtype=_VERTEX)
    if points.shape[1] == 2:
        rows["at"][:, 0], rows["at"][:, 1] = points[:, 0], -points[:, 1]
    else:
        rows["at"] = points
    rows["colour"] = np.clip(np.asarray(colours) * 255 + 0.5, 0, 255)
    data = GeomVertexData("flat", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    data.uncleanSetNumRows(len(rows))
    memoryview(data.modifyArray(0)).cast("B")[:] = rows.tobytes()
    primitive = kind(Geom.UHStatic)
    primitive.setIndexType(Geom.NTUint32)
    corners = primitive.modifyVertices()
    corners.uncleanSetNumRows(np.size(indices))
    memoryview(corners).cast("B")[:] = np.asarray(indices, dtype="<u4").tobytes()
    geom = Geom(data)
    geom.addPrimitive(primitive)
    return geom


class Curves:
    """Thin lines that are drawn anew at every call of `draw`, all as one thing for the graphics card."""

    def __init__(self, parent: NodePath, thickness: float = 2.0):
        self._node = GeomNode("curves")
        path = parent.attachNewNode(self._node)
        path.setAttrib(RenderModeAttrib.make(RenderModeAttrib.MFilled, thickness * window.size[1] / style.SCREEN_H))

    def draw(self, lines) -> None:
        """`lines`: (points (N, 2) in dp, colour) each."""
        self._node.removeAllGeoms()
        lines = [(points, tint) for points, tint in lines if len(points) > 1]
        if not lines:
            return
        starts = np.cumsum([0] + [len(points) for points, _ in lines])
        ends = [np.column_stack([np.arange(a, b - 1), np.arange(a + 1, b)]) for a, b in zip(starts, starts[1:])]
        colours = np.vstack([np.tile(tint, (len(points), 1)) for points, tint in lines])
        self._node.addGeom(make_geom(np.vstack([p for p, _ in lines]), colours, np.vstack(ends), GeomLines))


class Meter:
    """A bar that fills from the left."""

    def __init__(self, parent: NodePath, x, y, w, h, tint):
        self.path = Shape().rect(0, 0, w, h, tint).node(parent)
        self.path.setPos(x, -y, 0)
        self.share = None
        self.set(0.0)

    def set(self, share: float) -> None:
        share = float(np.clip(np.nan_to_num(share), 0, 1))
        if share == self.share:
            return
        self.share = share
        self.path.setSx(max(share, 1e-4))


class Panel:
    """A group of drawings that hangs on a corner or an edge of the window, and the places in it that can be clicked.

    `anchor`: (across, down) in shares of the window. `offset`: from there to the panel's top left corner.
    `layer`: higher ones are drawn over lower ones and are clicked first.
    """

    def __init__(self, name: str, anchor=(0.0, 0.0), offset=(0.0, 0.0), size=(0.0, 0.0), layer: int = 1):
        self.name, self.anchor, self.offset, self.size, self.layer = name, anchor, offset, size, layer
        self.root = camera.ui.attachNewNode(name)
        self.root.setScale(1 / style.SCREEN_H)
        self.root.setDepthTest(False)
        self.root.setDepthWrite(False)
        self.root.setTwoSided(True)
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.root.setBin("fixed", layer)
        self.regions: dict[str, tuple[tuple[float, float, float, float], Callable]] = {}
        self._hovered = None
        self.highlight = self.root.attachNewNode("highlight")
        self._visible = True
        self.arrange()

    def arrange(self) -> None:
        """After the window changed its shape."""
        self.x = self.anchor[0] * screen_width() + self.offset[0]
        self.y = self.anchor[1] * style.SCREEN_H + self.offset[1]
        self.root.setPos((self.x - screen_width() / 2) / style.SCREEN_H, 0.5 - self.y / style.SCREEN_H, 0)

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, on: bool) -> None:
        self._visible = bool(on)
        self.root.show() if on else self.root.hide()

    def covers(self, x: float, y: float) -> bool:
        return self._visible and 0 <= x - self.x <= self.size[0] and 0 <= y - self.y <= self.size[1]

    def region_at(self, x: float, y: float) -> str | None:
        return next((key for key, (rect, _) in self.regions.items() if inside(rect, x - self.x, y - self.y)), None)

    def hover(self, key: str | None) -> None:
        if key == self._hovered:
            return
        self._hovered = key
        self.highlight.removeNode()
        self.highlight = self.root.attachNewNode("highlight")
        if key in self.regions:
            Shape().rect(*self.regions[key][0], style.HOVER, 4).node(self.highlight)

    def remove(self) -> None:
        self.root.removeNode()


def inside(rect, x: float, y: float) -> bool:
    return rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]
