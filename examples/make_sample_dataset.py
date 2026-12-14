"""Build the example dataset in examples/sample_dataset/ from a full Exp_09 corpus,
or regenerate its derived annotations.

Step 1, only with ``--exp-root``: copy the selected frames (label file, AoLP image and
the four analyzer images, PNG metadata chunks removed), a database holding only their rows, and the run
configuration with the machine-specific output paths replaced, into
``<out>/Exp_09/<run folder>/``. The layout is the one the simulation writes, so every
script that takes an experiment root also accepts ``<out>/Exp_09``.

Step 2, always: derive the annotations of every frame in ``<out>/Exp_09`` with the
repository's own code and write them to ``<out>/annotations/``:

- ``obb/<stem>.txt``: Ultralytics OBB corner labels (``yolo.obb_convert``)
- ``points/<stem>.csv``: strip centres in pixels, header ``x,y``
  (``methods_comparison.prepare_csrnet_dataset._read_centroids``, written as there)
- ``density/<stem>.npy``: the 64 x 64 float32 CSRNet training target, produced by
  ``csrnet.csrnet_dataset.CSRNetDataset`` from those points (sigma 4, zero padding,
  8 x 8 block sum)

and a ``manifest.csv`` with one row per frame. ``<stem>`` is the AoLP file stem.

Usage, from the repository root (needs numpy, scipy, pandas, Pillow, torch):

    python -m examples.make_sample_dataset --exp-root <path/to/Exp_09>   # copy + derive
    python -m examples.make_sample_dataset                               # derive only
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import struct
import tempfile
from pathlib import Path

import numpy as np

from csrnet.csrnet_dataset import CSRNetDataset
from methods_comparison.data import _classify_regime
from methods_comparison.prepare_csrnet_dataset import _read_centroids
from yolo.obb_convert import convert_label_file

DEFAULT_OUT = Path(__file__).resolve().parent / "sample_dataset"

# (run folder, seed, measurement frames). The five frames of the first entry are the
# ones shown in panels B and C of the paper's Fig. 1.
SELECTION = [
    ("Exp_09_Polarized_OBB_strips2000_speedneg00075", 7, [350, 850, 950, 1350, 1950]),
    ("Exp_09_Polarized_OBB_strips2000_speedneg00075", 44, [950]),
    ("Exp_09_Polarized_OBB_strips1000_speedneg005", 7, [650, 1550]),
]
ANALYZERS = ("000", "045", "090", "135")


def _analyzer_paths(aolp_rel: str) -> list[str]:
    """Relative paths of the four analyzer images that belong to an AoLP image."""
    p = Path(aolp_rel)
    base = p.name.removesuffix("_aolp.png")
    pol = p.parent.parent
    return [str(pol / f"polar_{a}" / f"{base}_pol{a}.png") for a in ANALYZERS]


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
METADATA_CHUNKS = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}


def _copy_png_without_metadata(src: Path, dst: Path) -> None:
    """Copy a PNG and drop its text, EXIF and time chunks. Blender writes the path of
    the .blend file and the render date into them. Image data chunks are copied byte
    for byte, so the pixels are unchanged."""
    data = src.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"not a PNG: {src}")
    out, pos = [PNG_SIGNATURE], len(PNG_SIGNATURE)
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        end = pos + 12 + length
        if data[pos + 4:pos + 8] not in METADATA_CHUNKS:
            out.append(data[pos:end])
        pos = end
    dst.write_bytes(b"".join(out))


def copy_selection(exp_root: Path, dst_root: Path) -> None:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    by_run: dict[str, list[tuple[int, list[int]]]] = {}
    for run, seed, frames in SELECTION:
        by_run.setdefault(run, []).append((seed, frames))
    for run, picks in by_run.items():
        src, dst = exp_root / run, dst_root / run
        dst.mkdir(parents=True)
        scon = sqlite3.connect(src / "stripGen_results.db")
        schema = scon.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='results'").fetchone()[0]
        cols = [r[1] for r in scon.execute("PRAGMA table_info(results)")]
        dcon = sqlite3.connect(dst / "stripGen_results.db")
        dcon.execute(schema)
        for seed, frames in picks:
            q = (f"SELECT * FROM results WHERE random_seed=? AND measurement_frame IN "
                 f"({','.join('?' * len(frames))}) ORDER BY measurement_frame")
            rows = scon.execute(q, (seed, *frames)).fetchall()
            if len(rows) != len(frames):
                raise SystemExit(f"{run} seed {seed}: found {len(rows)} of {len(frames)} frames")
            for row in rows:
                rec = dict(zip(cols, row))
                dcon.execute(f"INSERT INTO results ({','.join(cols)}) VALUES "
                             f"({','.join('?' * len(cols))})", row)
                for rel in [rec["bbox_path"], rec["image_path_aolp"],
                            *_analyzer_paths(rec["image_path_aolp"])]:
                    (dst_root / rel).parent.mkdir(parents=True, exist_ok=True)
                    if rel.endswith(".png"):
                        _copy_png_without_metadata(exp_root / rel, dst_root / rel)
                    else:
                        shutil.copyfile(exp_root / rel, dst_root / rel)
        dcon.commit()
        dcon.close()
        scon.close()
        for cfg in sorted(src.glob("config_*.json")):
            c = json.loads(cfg.read_text())
            c["output_paths"] = {"render_output_path": f"./{run}/imgs",
                                 "db_output_path": f"./{run}"}
            (dst / cfg.name).write_text(json.dumps(c, indent=2) + "\n")


def derive(out: Path) -> list[dict]:
    exp = out / "Exp_09"
    ann = out / "annotations"
    if ann.exists():
        shutil.rmtree(ann)
    for sub in ("obb", "points", "density"):
        (ann / sub).mkdir(parents=True)

    rows = []
    for db in sorted(exp.glob("*/stripGen_results.db")):
        con = sqlite3.connect(db)
        con.row_factory = sqlite3.Row
        rows += [dict(r) | {"run_folder": db.parent.name} for r in con.execute(
            "SELECT * FROM results ORDER BY random_seed, measurement_frame")]
        con.close()

    manifest = []
    with tempfile.TemporaryDirectory() as tmp:
        # CSRNet layout: images/<split>/<name>.png and points_annotations/<split>/<name>.csv
        img_dir = Path(tmp) / "images" / "sample"
        pts_dir = Path(tmp) / "points_annotations" / "sample"
        img_dir.mkdir(parents=True)
        pts_dir.mkdir(parents=True)
        for r in rows:
            aolp = exp / r["image_path_aolp"]
            label = exp / r["bbox_path"]
            stem = aolp.stem
            (ann / "obb" / f"{stem}.txt").write_text("\n".join(convert_label_file(label)) + "\n")
            cents = _read_centroids(label)
            with (ann / "points" / f"{stem}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["x", "y"])
                for x, y in cents:
                    w.writerow([f"{x:.4f}", f"{y:.4f}"])
            shutil.copy(ann / "points" / f"{stem}.csv", pts_dir / f"{stem}.csv")
            (img_dir / f"{stem}.png").symlink_to(aolp.resolve())
            r["stem"], r["n_labels"] = stem, len(cents)

        ds = CSRNetDataset(root_dir=tmp, split="sample")
        for i, name in enumerate(ds.image_files):
            _, dmap = ds[i]
            np.save(ann / "density" / f"{Path(name).stem}.npy", dmap.squeeze(0).numpy())

    for r in rows:
        dmap = np.load(ann / "density" / f"{r['stem']}.npy")
        manifest.append({
            "stem": r["stem"],
            "run_folder": r["run_folder"],
            "number_of_strips": r["number_of_strips"],
            "belt_speed": r["belt_speed"],
            "random_seed": r["random_seed"],
            "measurement_frame": r["measurement_frame"],
            "strips_inside_box_count": r["strips_inside_box_count"],
            "density_regime": _classify_regime(int(r["strips_inside_box_count"])),
            "density_2d": round(r["density_2d"], 4),
            "density_3d": round(r["density_3d"], 4),
            "n_labels": r["n_labels"],
            "density_map_sum": round(float(dmap.sum()), 3),
        })
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exp-root", type=Path, default=None,
                    help="full Exp_09 corpus to copy the selection from (omit to derive only)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.exp_root is not None:
        copy_selection(args.exp_root, args.out / "Exp_09")
    m = derive(args.out)
    print(f"{len(m)} frames -> {args.out}")
    for r in m:
        print(f"  {r['run_folder']} seed {r['random_seed']} frame {r['measurement_frame']}: "
              f"{r['n_labels']} labels, density sum {r['density_map_sum']}, {r['density_regime']}")


if __name__ == "__main__":
    main()
