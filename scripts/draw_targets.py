"""Draw the neural CA target images in ``assets/nca/targets/``.

    python scripts/draw_targets.py

Original drawings with a transparent background, so a CA has to form a shape and not fill a square.
The middle pixel, where the seed goes, is inside each shape.
"""

from __future__ import annotations

from collections.abc import Callable
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 32
SCALE = 16  # drawn large, then reduced, for smooth edges
OUT = Path(__file__).resolve().parent.parent / "assets" / "nca" / "targets"
Point = tuple[float, float]


def scaled(points: list[Point]) -> list[Point]:
    return [(x * SCALE, y * SCALE) for x, y in points]


def ellipse(cx: float, cy: float, rx: float, ry: float, turn: float = 0.0) -> list[Point]:
    c, s = cos(turn), sin(turn)
    angles = [2 * pi * i / 120 for i in range(120)]
    offsets = [(rx * cos(a), ry * sin(a)) for a in angles]
    return scaled([(cx + c * x - s * y, cy + s * x + c * y) for x, y in offsets])


def leaf(draw: ImageDraw.ImageDraw) -> None:
    """No symmetry at all: a tilted leaf with a stem, one half darker than the other."""
    tip, base = (27.0, 4.0), (8.0, 25.0)

    def edge(side: float) -> list[Point]:
        # Quadratic curve from base to tip, pulled sideways.
        mx, my = (tip[0] + base[0]) / 2 + side * 11, (tip[1] + base[1]) / 2 + side * 10
        ts = [i / 60 for i in range(61)]
        return [
            tuple((1 - t) ** 2 * b + 2 * t * (1 - t) * m + t * t * e
                  for b, m, e in zip(base, (mx, my), tip, strict=True))
            for t in ts
        ]  # type: ignore[misc]  # fmt: skip

    draw.line(scaled([(3.5, 29.0), base]), fill="#7a4a21", width=2 * SCALE)
    draw.polygon(scaled(edge(-1) + edge(1)[::-1]), fill="#58b947")
    draw.polygon(scaled([*edge(1), *[tip, base]]), fill="#2f8f3a")
    draw.line(scaled([base, (24.0, 7.5)]), fill="#d8f0a0", width=SCALE)


def butterfly(draw: ImageDraw.ImageDraw) -> None:
    """Mirror symmetry: left and right halves match."""
    for side in (-1, 1):
        draw.polygon(ellipse(16 + side * 7.0, 11.5, 7.2, 5.6, side * -0.6), fill="#f08a24")
        draw.polygon(ellipse(16 + side * 5.8, 21.5, 5.4, 4.6, side * 0.6), fill="#d9481c")
        draw.polygon(ellipse(16 + side * 8.2, 10.8, 2.6, 2.0), fill="#ffe08a")
    draw.polygon(ellipse(16, 16, 1.9, 9.5), fill="#3b2a20")


def rpentomino(draw: ImageDraw.ImageDraw) -> None:
    """The R-pentomino, the small Life pattern that runs for 1103 generations."""
    side, left, top = 8.0, 4.0, 4.0
    colours = {(1, 0): "#3a6fd8", (2, 0): "#5b8df0", (0, 1): "#7a5bd0", (1, 1): "#f2c14e",
               (1, 2): "#2aa6a1"}  # fmt: skip
    for (column, row), colour in colours.items():
        x, y = left + column * side, top + row * side
        box = [x * SCALE, y * SCALE, (x + side) * SCALE - 1, (y + side) * SCALE - 1]  # inclusive
        draw.rectangle(box, fill=colour)


TARGETS: dict[str, Callable[[ImageDraw.ImageDraw], None]] = {
    "leaf": leaf,
    "butterfly": butterfly,
    "rpentomino": rpentomino,
}


def render(name: str) -> Image.Image:
    # Reduce premultiplied colours, or the transparent background darkens the edges.
    large = Image.new("RGBA", (SIZE * SCALE, SIZE * SCALE), (0, 0, 0, 0))
    TARGETS[name](ImageDraw.Draw(large))
    small = large.convert("RGBa").resize((SIZE, SIZE), Image.Resampling.BOX)
    return small.convert("RGBA")


def main() -> int:
    for name in TARGETS:
        render(name).save(OUT / f"{name}.png", optimize=True)
        print(f"wrote {OUT / name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
