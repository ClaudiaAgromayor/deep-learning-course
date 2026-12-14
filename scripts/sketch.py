"""A tiny pen-on-paper SVG toolkit for the diagrams of the notes.

Text is converted to outlines, so the pictures look the same everywhere.
It uses the Ink Free font that ships with Windows; set SKETCH_FONT to use another one.
"""
import math
import os
import random
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

INK, BLUE, RED, GREEN, PENCIL = "#23262d", "#2450a8", "#b53a2d", "#2c7048", "#8b9099"
PAPER, MARKER = "#fffdf8", "#ffe35c"

_CANDIDATES = [os.environ.get("SKETCH_FONT", ""), "C:/Windows/Fonts/Inkfree.ttf", "/mnt/c/Windows/Fonts/Inkfree.ttf"]
_FONT = TTFont(next(p for p in _CANDIDATES if p and os.path.exists(p)))
_GLYPHS, _CMAP = _FONT.getGlyphSet(), _FONT.getBestCmap()
_UNITS = _FONT["head"].unitsPerEm


class Sketch:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.width, self.height, self.title = width, height, title
        self.rng = random.Random(title)  # same wobble every run
        self.items: list[str] = []
        self.glyphs: dict[str, str] = {}

    # ---- strokes ---------------------------------------------------------------
    def _j(self, amount: float) -> float:
        return self.rng.uniform(-amount, amount)

    def _path(self, d, color, width, opacity=1.0, fill="none", dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}"{extra}/>')

    def _stroke(self, x1, y1, x2, y2, amount):
        length = math.hypot(x2 - x1, y2 - y1) or 1
        nx, ny = -(y2 - y1) / length, (x2 - x1) / length
        sway = min(amount * 2.2, 0.6 + length * 0.012)
        a, b = self._j(sway), self._j(sway)
        return (f"M{x1 + self._j(amount):.1f} {y1 + self._j(amount):.1f} "
                f"C{x1 + (x2 - x1) * .33 + nx * a:.1f} {y1 + (y2 - y1) * .33 + ny * a:.1f} "
                f"{x1 + (x2 - x1) * .67 + nx * b:.1f} {y1 + (y2 - y1) * .67 + ny * b:.1f} "
                f"{x2 + self._j(amount):.1f} {y2 + self._j(amount):.1f}")

    def line(self, x1, y1, x2, y2, color=INK, width=2.0, dash=None):
        self._path(self._stroke(x1, y1, x2, y2, 1.1), color, width, dash=dash)

    def curve(self, points, color=INK, width=2.2, dash=None, wobble=0.8):
        """A smooth line through the points."""
        pts = [(x + self._j(wobble), y + self._j(wobble)) for x, y in points]
        d = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"
        for i in range(len(pts) - 1):
            p0, p1, p2 = pts[max(i - 1, 0)], pts[i], pts[i + 1]
            p3 = pts[min(i + 2, len(pts) - 1)]
            d += (f" C{p1[0] + (p2[0] - p0[0]) / 6:.1f} {p1[1] + (p2[1] - p0[1]) / 6:.1f}"
                  f" {p2[0] - (p3[0] - p1[0]) / 6:.1f} {p2[1] - (p3[1] - p1[1]) / 6:.1f}"
                  f" {p2[0]:.1f} {p2[1]:.1f}")
        self._path(d, color, width, dash=dash)

    def box(self, x, y, w, h, color=INK, width=2.0, fill=None):
        if fill:
            self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
        for opacity, amount in ((1.0, 1.2), (0.3, 2.0)):  # a second, lighter pass of the pen
            sides = [(x - 2, y, x + w + 1, y), (x + w, y - 2, x + w, y + h + 1),
                     (x + w + 2, y + h, x - 1, y + h), (x, y + h + 2, x, y - 1)]
            for side in sides:
                self._path(self._stroke(*side, amount), color, width, opacity)

    def oval(self, cx, cy, rx, ry, color=INK, width=2.2, dash=None):
        start = self.rng.uniform(3.6, 4.4)
        points = []
        for i in range(27):  # goes slightly past the start, like a hand does
            a = start + i / 24 * 2 * math.pi
            r = 1 + self._j(0.012) + 0.012 * i / 26
            points.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
        self.curve(points, color, width, dash, wobble=0.3)

    def arrow(self, x1, y1, x2, y2, color=INK, width=2.0, bend=0.0, head=11):
        length = math.hypot(x2 - x1, y2 - y1) or 1
        mx = (x1 + x2) / 2 - (y2 - y1) / length * bend
        my = (y1 + y2) / 2 + (x2 - x1) / length * bend
        if bend:
            self.curve([(x1, y1), (mx, my), (x2, y2)], color, width)
        else:
            self.line(x1, y1, x2, y2, color, width)
        angle = math.atan2(y2 - my, x2 - mx)
        for side in (0.48, -0.48):
            self.line(x2 - head * math.cos(angle + side), y2 - head * math.sin(angle + side), x2, y2, color, width)

    def dot(self, x, y, r=5.0, color=INK, hollow=False):
        if hollow:
            self.oval(x, y, r, r, color, 1.6)
        else:
            self.items.append(f'<circle cx="{x + self._j(.6):.1f}" cy="{y + self._j(.6):.1f}" r="{r}" fill="{color}"/>')

    def hatch(self, x, y, w, h, color=PENCIL, gap=7.0, width=1.3):
        """Diagonal pencil shading inside a rectangle."""
        c = gap
        while c < w + h:
            self._path(self._stroke(x + max(c - h, 0), y + min(c, h), x + min(c, w), y + max(c - w, 0), .6),
                       color, width, 0.8)
            c += gap

    # ---- text ------------------------------------------------------------------
    def width_of(self, text: str, size: float) -> float:
        return sum(_GLYPHS[self._glyph_name(c)].width for c in text) * size / _UNITS

    @staticmethod
    def _glyph_name(char: str) -> str:
        if ord(char) not in _CMAP:
            raise ValueError(f"the font has no glyph for {char!r}")
        return _CMAP[ord(char)]

    def text(self, x, y, text, size=22.0, color=INK, anchor="start", marker=False, angle=0.0):
        total = self.width_of(text, size)
        pivot = x
        x -= {"start": 0, "middle": total / 2, "end": total}[anchor]
        if not angle and (x < 2 or x + total > self.width - 2):
            raise ValueError(f"text outside the picture: {text!r}")
        if marker:  # highlighter stroke under the words
            y_mid = y - size * 0.3
            self._path(self._stroke(x - 4, y_mid + 1, x + total + 6, y_mid - 1, 1.5), MARKER, size * 0.8, 0.75)
        scale, pen_x, uses = size / _UNITS, 0, []
        for char in text:
            name = self._glyph_name(char)
            if char != " ":
                if name not in self.glyphs:
                    pen = SVGPathPen(_GLYPHS)
                    _GLYPHS[name].draw(pen)
                    self.glyphs[name] = pen.getCommands()
                uses.append(f'<use href="#g-{name}" x="{pen_x}"/>')
            pen_x += _GLYPHS[name].width
        turn = f"rotate({angle} {pivot:.1f} {y:.1f}) " if angle else ""
        self.items.append(f'<g fill="{color}" stroke="{color}" stroke-width="{_UNITS * .012:.0f}" '
                          f'transform="{turn}translate({x:.1f} {y:.1f}) scale({scale:.5f} {-scale:.5f})">'
                          + "".join(uses) + "</g>")
        return total

    # ---- shortcuts ------------------------------------------------------------
    def label_box(self, x, y, w, h, text, color=INK, size=22.0, note=None, fill=None):
        """A box with centred words, and an optional smaller line under them."""
        self.box(x, y, w, h, color, fill=fill)
        middle = y + h / 2 + size * 0.34
        self.text(x + w / 2, middle - (10 if note else 0), text, size, color, "middle")
        if note:
            self.text(x + w / 2, middle + 16, note, size * 0.75, PENCIL, "middle")

    def cells(self, x, y, values, cw=40, ch=32, color=INK, size=19.0, shade=None):
        """A small table of numbers. `shade(row, col)` may return a colour to pencil it."""
        rows, cols = len(values), len(values[0])
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                colour = shade(r, c) if shade else None
                if colour:
                    self.hatch(x + c * cw + 1, y + r * ch + 1, cw - 2, ch - 2, colour, 6, 1.1)
                if value != "":
                    self.text(x + c * cw + cw / 2, y + r * ch + ch / 2 + size * 0.34, str(value), size, INK, "middle")
        for r in range(rows + 1):
            self.line(x, y + r * ch, x + cols * cw, y + r * ch, color, 1.5)
        for c in range(cols + 1):
            self.line(x + c * cw, y, x + c * cw, y + rows * ch, color, 1.5)

    def axes(self, x, y, w, h, xlabel="", ylabel="", size=19.0):
        """(x, y) is the origin, bottom left."""
        self.arrow(x - 2, y, x + w, y, head=9)
        self.arrow(x, y + 2, x, y - h, head=9)
        if xlabel:
            self.text(x + w / 2, y + size + 7, xlabel, size, INK, "middle")
        if ylabel:
            self.text(x - 8, y - h / 2, ylabel, size, INK, "middle", angle=-90)

    def plot(self, x, y, w, h, function, xlim, ylim, color=INK, width=2.5, steps=28, dash=None):
        """Draw y = function(t) inside the frame whose bottom left corner is (x, y)."""
        points = []
        for i in range(steps + 1):
            t = xlim[0] + (xlim[1] - xlim[0]) * i / steps
            v = min(max(function(t), ylim[0]), ylim[1])
            points.append((x + w * i / steps, y - h * (v - ylim[0]) / (ylim[1] - ylim[0])))
        self.curve(points, color, width, dash, wobble=0.35)

    def save(self, path: Path) -> None:
        defs = "".join(f'<path id="g-{name}" d="{d}"/>' for name, d in sorted(self.glyphs.items()))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
               f'viewBox="0 0 {self.width} {self.height}" role="img"><title>{self.title}</title>'
               f'<defs>{defs}</defs><rect width="100%" height="100%" rx="8" fill="{PAPER}"/>'
               + "".join(self.items) + "</svg>\n")
        path.write_text(svg, encoding="utf-8", newline="\n")
        print("saved", path.name, f"{len(svg) // 1024} KB")
