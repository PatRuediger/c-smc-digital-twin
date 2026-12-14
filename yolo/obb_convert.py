"""Convert the six-field oriented-box labels of simulation/annotation.py to the
Ultralytics OBB (DOTA) eight-corner format.

simulation/annotation.py writes one line per strip:

    class x_center y_center norm_len norm_width angle_rad

- x_center, y_center are normalised image coordinates with y running top-down
  (annotation.py flips y before writing).
- norm_len is the projected long axis, norm_width the short axis, both normalised by
  the (square) measurement box.
- angle_rad is used as stored; annotation.py has already negated it into the
  y-down image frame.

Ultralytics OBB expects ``class x1 y1 x2 y2 x3 y3 x4 y4`` with normalised corners.

Image and measurement box are both square (512 x 512 px, 15 x 15 units), so the
corner computation is the same in x and y. The convention is identical to
``methods_comparison/make_fig2_multiformat.py:_obb_polygon``.
"""
from __future__ import annotations

import math
from pathlib import Path


def obb_to_corners(x, y, norm_len, norm_width, angle):
    """Return the four normalised corners of an oriented box."""
    dx, dy = math.cos(angle), math.sin(angle)   # long axis
    px, py = -dy, dx                             # short axis (perpendicular)
    hl, hw = norm_len / 2.0, norm_width / 2.0
    return [(x + s1 * hl * dx + s2 * hw * px,
             y + s1 * hl * dy + s2 * hw * py)
            for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def to_dota_line(cls, x, y, norm_len, norm_width, angle, clamp=True):
    """Format one box as an Ultralytics OBB label line; corners clamped to [0, 1]."""
    corners = obb_to_corners(x, y, norm_len, norm_width, angle)
    if clamp:
        corners = [(min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy))) for cx, cy in corners]
    coords = " ".join(f"{v:.6f}" for c in corners for v in c)
    return f"{int(cls)} {coords}"


def convert_label_file(txt_path: Path) -> list[str]:
    """Convert one label file. Lines without six fields or with a non-positive
    length or width are skipped."""
    out = []
    for line in Path(txt_path).read_text().splitlines():
        p = line.split()
        if len(p) != 6:
            continue
        cls, x, y, nl, nw, ang = int(p[0]), *(float(v) for v in p[1:])
        if nl <= 0 or nw <= 0:
            continue
        out.append(to_dota_line(cls, x, y, nl, nw, ang))
    return out
