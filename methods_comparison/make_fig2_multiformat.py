#!/usr/bin/env python3
"""Paper Fig. 1 ("Systematic parameter control and multi-format ground truth") and the
density-map self-consistency check of its panel D.

The file name dates from a draft in which this was Fig. 2.

Panels, all built from the Exp_09 sweep (density database, AoLP renders, oriented-box
label files):
  A  temporal density evolution  (density_2d against frame, 5 strip counts x 4 belt speeds)
  B  density progression         (4 AoLP frames of one run, cyclic colormap, rho_2D, rho_3D)
  C  multi-format ground truth   (AoLP input, oriented boxes, centroids, density map)
  D  annotation self-consistency (density-map integral against point count)

Panel D: for an evenly strided sample of about 800 labelled frames over all run folders,
the strip centres are rounded to the nearest pixel of a 512 x 512 map (coincident points
add up), the map is convolved with a Gaussian of sigma 4 px using reflective boundary
handling (``scipy.ndimage.gaussian_filter(mode="reflect")``), and the relative difference
between the map's integral and the number of labels is reported. Reflective boundaries
conserve the integral, so the check tests the conversion from points to density. The
CSRNet training targets (``csrnet/csrnet_dataset.py``) differ: they use zero padding
(``mode="constant"``), truncate point coordinates and set coincident points to one, so
their integral loses the kernel mass beyond the image border. Panel C shows a map built
with zero padding.

Oriented boxes are drawn with the convention of ``yolo/obb_convert.py``: centre
(x*W, y*H), long axis norm_len*W along (cos a, sin a), short axis norm_width*H
perpendicular, angle used as stored.

Panels B and C need frames 350, 850, 950, 1350 and 1950 of seed 7 of
``Exp_09_Polarized_OBB_strips2000_speedneg00075``; the example dataset in
``examples/sample_dataset/`` contains them.

Usage, from the repository root:

    python -m methods_comparison.make_fig2_multiformat --exp-root <path/to/Exp_09> --out fig1.pdf
    python -m methods_comparison.make_fig2_multiformat --exp-root <path/to/Exp_09> --check-only

Deterministic. ``--check-only`` computes and prints the panel D statistic without
drawing the figure.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

SIGMA = 4  # CSRNet density-map kernel (csrnet_dataset.py)
RUN_GLOB = "Exp_09_Polarized_OBB_strips*"
# strip-count -> colour, belt-speed -> linestyle (matches the original legend)
COUNT_COLOR = {1000: "#1f77b4", 1250: "#7f7f7f", 1500: "#ff7f0e", 1750: "#e6b800", 2000: "#2ca02c"}
SPEED_STYLE = {-0.05: "-", -0.025: "--", -0.0125: "-.", -0.0075: ":"}
CFG_B = "Exp_09_Polarized_OBB_strips2000_speedneg00075"  # panel-B/C source run
SEED_BC = 7
FRAMES_B = [350, 850, 1350, 1950]  # sparse -> dense progression
FRAME_C = 950                       # moderate density: individual oriented boxes stay legible
B_CMAP = "twilight_shifted"         # cyclic colormap for the AoLP angle


def _load_gray(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L"), dtype=np.uint8)


def _read_obb(txt: Path):
    """Return list of (xc, yc, norm_len, norm_width, angle) from an OBB label file."""
    out = []
    for line in txt.read_text().splitlines():
        q = line.split()
        if len(q) == 6:
            out.append(tuple(float(v) for v in q[1:]))
    return out


def _obb_polygon(xc, yc, L, Wd, ang, W, H):
    cx, cy, hl, hw = xc * W, yc * H, L * W / 2, Wd * H / 2
    dx, dy = np.cos(ang), np.sin(ang)
    px, py = -dy, dx
    return [(cx + s1 * hl * dx + s2 * hw * px, cy + s1 * hl * dy + s2 * hw * py)
            for s1, s2 in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]


def _density_map(centroids, W, H, mode="constant"):
    """Full-resolution Gaussian density map; points rounded to the nearest pixel,
    coincident points add up. mode='constant' uses zero padding like the CSRNet training
    target (csrnet_dataset.py). mode='reflect' conserves the integral and is used for
    the self-consistency check (panel D), where mass lost at the border would otherwise
    look like a count error."""
    m = np.zeros((H, W), dtype=np.float32)
    for cx, cy in centroids:
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < W and 0 <= iy < H:
            m[iy, ix] += 1.0
    return gaussian_filter(m, sigma=SIGMA, mode=mode, cval=0.0)


# ----------------------------------------------------------------------------- data
def _panel_a_data(exp_root: Path):
    groups = {}  # (strips, speed) -> {seed: {frame: d2d}}
    for cfg in sorted(exp_root.glob(RUN_GLOB)):
        db = cfg / "stripGen_results.db"
        if not db.exists():
            continue
        con = sqlite3.connect(db)
        for strips, speed, seed, frame, d2d in con.execute(
            "SELECT number_of_strips, belt_speed, random_seed, measurement_frame, density_2d FROM results"
        ):
            groups.setdefault((strips, round(speed, 4)), {}).setdefault(seed, {})[frame] = d2d
        con.close()
    return groups


def _panel_d_errors(exp_root: Path, sample_size: int = 800):
    """Integration error (%) = (sum(density map) - N points) / N over an evenly strided
    sample of about ``sample_size`` frames; frames without labels are skipped."""
    rows = []
    for cfg in sorted(exp_root.glob(RUN_GLOB)):
        db = cfg / "stripGen_results.db"
        if not db.exists():
            continue
        con = sqlite3.connect(db)
        rows += [(cfg, bp) for (bp,) in con.execute("SELECT bbox_path FROM results")]
        con.close()
    rows = rows[::max(1, len(rows) // sample_size)]  # evenly strided sample
    errs = []
    for cfg, bp in rows:
        txt = exp_root / bp
        if not txt.exists():
            continue
        labels = _read_obb(txt)
        n = len(labels)
        if n == 0:
            continue
        cents = [(x * 512, y * 512) for x, y, *_ in labels]
        integral = float(_density_map(cents, 512, 512, mode="reflect").sum())
        errs.append((integral - n) / n * 100.0)
    return np.array(errs)


# ----------------------------------------------------------------------------- figure
def _summary(errs: np.ndarray) -> str:
    within = float(np.mean(np.abs(errs) <= 2.0) * 100.0)
    return (f"panel D: n={len(errs)} mean={errs.mean():.3f}% sd={errs.std():.3f}% "
            f"min={errs.min():.3f}% max={errs.max():.3f}% within_2pct={within:.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paper Fig. 1 and the panel D density-map check.")
    ap.add_argument("--exp-root", type=Path, required=True,
                    help="folder containing the Exp_09_Polarized_OBB_* run folders")
    ap.add_argument("--out", type=Path, default=Path("Figure_1_Systematic_Parameter_Control.pdf"),
                    help="output PDF; a PNG preview is written next to it")
    ap.add_argument("--sample-size", type=int, default=800,
                    help="approximate number of frames for panel D (default 800)")
    ap.add_argument("--check-only", action="store_true",
                    help="only compute and print the panel D statistic")
    args = ap.parse_args(argv)
    exp_root, out = args.exp_root, args.out

    errs = _panel_d_errors(exp_root, args.sample_size)
    if len(errs) == 0:
        raise SystemExit(f"no labelled frames found under {exp_root}")
    if args.check_only:
        print(_summary(errs))
        return
    groups = _panel_a_data(exp_root)

    src = exp_root / CFG_B
    aolp_dir = src / "imgs/polarization_output/aolp"

    def frame_stem(frame):
        hits = sorted(aolp_dir.glob(f"*seed{SEED_BC}_frame{frame:04d}_aolp.png"))
        return hits[0] if hits else None

    con = sqlite3.connect(src / "stripGen_results.db")
    dbrow = {f: (n, d2, d3) for f, n, d2, d3 in con.execute(
        "SELECT measurement_frame, strips_inside_box_count, density_2d, density_3d "
        "FROM results WHERE random_seed=?", (SEED_BC,))}
    con.close()

    fig = plt.figure(figsize=(15.5, 9.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], height_ratios=[1.0, 0.85],
                          hspace=0.26, wspace=0.13, left=0.05, right=0.985, top=0.915, bottom=0.07)

    # ---- A: temporal density evolution ----
    axA = fig.add_subplot(gs[0, 0])
    for (strips, speed), seeds in sorted(groups.items()):
        frames = sorted({f for s in seeds.values() for f in s})
        stack = np.array([[s.get(f, np.nan) for f in frames] for s in seeds.values()])
        mean = np.nanmean(stack, axis=0)
        lo, hi = np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
        c = COUNT_COLOR.get(strips, "0.3")
        ls = SPEED_STYLE.get(speed, "-")
        axA.fill_between(frames, lo, hi, color="0.6", alpha=0.18, lw=0)
        axA.plot(frames, mean, color=c, ls=ls, lw=1.6)
    axA.set_xlabel("simulation frame", fontsize=10)
    axA.set_ylabel("2D coverage density", fontsize=10)
    axA.set_title("A. Temporal density evolution (mean $\\pm$ range over seeds)",
                  fontsize=11, loc="left", fontweight="bold")
    axA.set_ylim(0, 0.72)
    axA.tick_params(labelsize=9)
    leg1 = axA.legend(
        handles=[Line2D([], [], color=c, lw=2.2, label=f"N = {n}") for n, c in COUNT_COLOR.items()],
        title="strip count", fontsize=8, title_fontsize=8.5, loc="upper left", frameon=True)
    axA.add_artist(leg1)
    axA.legend(
        handles=[Line2D([], [], color="0.3", ls=ls, lw=1.6, label=f"v = {v}") for v, ls in SPEED_STYLE.items()],
        title="belt speed", fontsize=8, title_fontsize=8.5, loc="lower right", frameon=True)

    # ---- C: multi-format ground truth (2x2) ----
    stemC = frame_stem(FRAME_C)
    imgC = _load_gray(stemC)
    Hc, Wc = imgC.shape
    txtC = src / "imgs" / (stemC.name.replace("_aolp.png", ".txt"))
    labelsC = _read_obb(txtC)
    centsC = [(x * Wc, y * Hc) for x, y, *_ in labelsC]
    dmapC = _density_map(centsC, Wc, Hc)

    gsC = gs[0, 1].subgridspec(2, 2, hspace=0.13, wspace=0.06)
    tiles = [
        ("input (AoLP)", lambda ax: ax.imshow(imgC, cmap="gray", vmin=0, vmax=255)),
        ("oriented boxes (OBB)", None),
        ("centroids", None),
        ("density map", lambda ax: ax.imshow(dmapC, cmap="magma")),
    ]
    for k, (label, draw) in enumerate(tiles):
        ax = fig.add_subplot(gsC[k // 2, k % 2])
        if k == 1:
            ax.imshow(imgC, cmap="gray", vmin=0, vmax=255)
            for x, y, L, Wd, a in labelsC:
                ax.add_patch(Polygon(_obb_polygon(x, y, L, Wd, a, Wc, Hc), closed=True,
                                     fill=False, edgecolor="#39ff14", lw=1.0,
                                     path_effects=[pe.withStroke(linewidth=2.4, foreground="black")]))
        elif k == 2:
            ax.imshow(np.zeros_like(imgC), cmap="gray", vmin=0, vmax=255)
            cx = [c[0] for c in centsC]
            cy = [c[1] for c in centsC]
            ax.scatter(cx, cy, s=2.2, c="#18e0e0", marker=".", linewidths=0)
        else:
            draw(ax)
        ax.set_title(label, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, Wc)
        ax.set_ylim(Hc, 0)
    fig.text(0.72, 0.965, "C. Multi-format ground truth (single frame)",
             ha="center", fontsize=11, fontweight="bold")

    # ---- B: density progression ----
    gsB = gs[1, 0].subgridspec(1, len(FRAMES_B), wspace=0.06)
    for k, fr in enumerate(FRAMES_B):
        ax = fig.add_subplot(gsB[k])
        stem = frame_stem(fr)
        ax.imshow(_load_gray(stem), cmap=B_CMAP, vmin=0, vmax=255)
        n, d2, d3 = dbrow.get(fr, (0, 0.0, 0.0))
        ax.set_title(f"$n$ = {n}\n$\\rho_{{2D}}$ = {d2:.2f}, $\\rho_{{3D}}$ = {d3:.2f}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.28, 0.415, "B. Density progression (AoLP, cyclic colormap)",
             ha="center", fontsize=11, fontweight="bold")

    # ---- D: annotation verification ----
    axD = fig.add_subplot(gs[1, 1])
    axD.hist(errs, bins=60, color="#2a7f7f", alpha=0.85)
    for thr in (-2, 2):
        axD.axvline(thr, color="#c0392b", ls="--", lw=1.2)
    axD.text(2.1, axD.get_ylim()[1] * 0.9, "2% threshold", color="#c0392b", fontsize=8.5, va="top")
    axD.text(0.03, 0.97, f"$\\mu$ = {errs.mean():.2f}%\n$\\sigma$ = {errs.std():.2f}%\n$n$ = {len(errs)}",
             transform=axD.transAxes, va="top", ha="left", fontsize=8.5,
             bbox=dict(boxstyle="round", fc="#fdf3d0", ec="0.7"))
    axD.set_xlim(-5, 5)
    axD.set_xlabel("density-map integration error (%)", fontsize=10)
    axD.set_ylabel("frequency", fontsize=10)
    axD.set_title("D. Annotation verification", fontsize=11, loc="left", fontweight="bold")
    axD.tick_params(labelsize=9)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=200)
    fig.savefig(str(out.with_suffix(".png")), dpi=130)
    print(f"panel A groups: {len(groups)}")
    print(_summary(errs))
    print(f"panel C: {len(labelsC)} OBB labels on {stemC.name}")
    print(f"wrote {out}")
    print(f"wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
