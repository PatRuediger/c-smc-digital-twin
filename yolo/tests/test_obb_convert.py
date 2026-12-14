import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obb_convert import obb_to_corners, to_dota_line, convert_label_file


def _approx(a, b, tol=1e-6):
    return all(abs(ai - bi) < tol for ai, bi in zip(a, b))


def test_axis_aligned_box():
    # angle 0: long axis horizontal -> corners at x +/- len/2, y +/- width/2
    c = obb_to_corners(0.5, 0.5, 0.2, 0.05, 0.0)
    xs = sorted({round(p[0], 6) for p in c})
    ys = sorted({round(p[1], 6) for p in c})
    assert xs == [0.4, 0.6]
    assert ys == [0.475, 0.525]


def test_vertical_box():
    # angle pi/2: long axis vertical -> x +/- width/2, y +/- len/2
    c = obb_to_corners(0.5, 0.5, 0.2, 0.05, math.pi / 2)
    xs = sorted({round(p[0], 6) for p in c})
    ys = sorted({round(p[1], 6) for p in c})
    assert xs == [0.475, 0.525]
    assert ys == [0.4, 0.6]


def test_parity_with_make_fig2_obb_polygon():
    # normalised corners must equal make_fig2_multiformat._obb_polygon / 512 for a square image
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from methods_comparison.make_fig2_multiformat import _obb_polygon
    x, y, L, W, a = 0.3123, 0.7742, 0.067, 0.02, 1.0844
    ours = obb_to_corners(x, y, L, W, a)
    theirs = [(px / 512.0, py / 512.0) for px, py in _obb_polygon(x, y, L, W, a, 512, 512)]
    for o, t in zip(ours, theirs):
        assert _approx(o, t, tol=1e-6)


def test_dota_line_format_and_clamp():
    line = to_dota_line(0, 0.99, 0.99, 0.2, 0.05, 0.0, clamp=True)
    parts = line.split()
    assert parts[0] == "0" and len(parts) == 9
    coords = [float(v) for v in parts[1:]]
    assert all(0.0 <= v <= 1.0 for v in coords)  # clamped


def test_convert_label_file_skips_malformed(tmp_path):
    # Test that convert_label_file correctly skips malformed lines
    label_file = tmp_path / "labels.txt"
    label_file.write_text(
        "0 0.5 0.5 0.2 0.05 0.0\n"      # VALID: 6 fields, norm_len > 0, norm_width > 0
        "0 0.5 0.5 0.2 0.05\n"          # SKIP: only 5 fields
        "0 0.5 0.5 0.0 0.05 0.0\n"      # SKIP: norm_len <= 0
        "0 0.5 0.5 0.2 -0.05 0.0\n"     # SKIP: norm_width <= 0
    )

    result = convert_label_file(label_file)

    # Should have exactly 1 DOTA line (only the first valid line)
    assert len(result) == 1
    parts = result[0].split()
    assert parts[0] == "0"
    assert len(parts) == 9  # class + 8 coordinates
