"""Build a run-disjoint AoLP dataset for Ultralytics YOLO-OBB training.

- images: the AoLP renders (``aolp/*_aolp.png``) of an experiment root, copied (or
  symlinked with ``--link``) into ``images/{train,val}``
- labels: the six-field labels converted to the Ultralytics OBB corner format by
  ``yolo.obb_convert``, written to ``labels/{train,val}``
- split: whole generation runs, i.e. (configuration, seed) pairs. Per configuration
  ``--val-seeds`` seeds go to validation and the next ``--train-seeds`` seeds to
  training; any remaining seeds are not used.
- size: every ``--frame-stride``-th measurement frame of each selected run

The experiment root is the folder that contains the ``Exp_09_Polarized_OBB_*`` run
folders, each with a ``stripGen_results.db``. The database stores image and label
paths relative to that root.

With the 20-configuration sweep of the paper (5 seeds and 33 measurement frames per
configuration) and the defaults below this gives 440 training and 220 validation
frames; see docs/datasets.md.

Usage, from the repository root:

    python -m yolo.build_obb_dataset --exp-root <path/to/Exp_09> --out <dataset_dir>
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
from pathlib import Path

from yolo.obb_convert import convert_label_file

RUN_GLOB = "Exp_09_Polarized_OBB_strips*"


def _runs(exp_root: Path) -> dict[str, list[int]]:
    """{config_name: sorted seeds} for every run folder that has a database."""
    runs = {}
    for cfg in sorted(exp_root.glob(RUN_GLOB)):
        db = cfg / "stripGen_results.db"
        if not db.exists():
            continue
        con = sqlite3.connect(db)
        seeds = sorted({s for (s,) in con.execute("SELECT DISTINCT random_seed FROM results")})
        con.close()
        runs[cfg.name] = seeds
    return runs


def plan_split(run_keys, val_seeds=1, train_seeds=2, rng_seed=0):
    """Assign whole runs to train and val.

    run_keys: iterable of (config, seed). Configurations are processed in order of
    first appearance; one ``random.Random(rng_seed)`` shuffles the sorted seed list of
    each configuration in turn. The first ``val_seeds`` shuffled seeds go to val, the
    next ``train_seeds`` to train, the rest are dropped.
    """
    rng = random.Random(rng_seed)
    by_cfg: dict[str, list[int]] = {}
    for c, s in run_keys:
        by_cfg.setdefault(c, []).append(s)
    train, val = [], []
    for c, seeds in by_cfg.items():
        seeds = sorted(seeds)
        rng.shuffle(seeds)
        val += [(c, s) for s in seeds[:val_seeds]]
        train += [(c, s) for s in seeds[val_seeds:val_seeds + train_seeds]]
    return {"train": sorted(train), "val": sorted(val)}


def _aolp_and_label(exp_root: Path, cfg_name: str, seed: int, stride: int):
    """Yield (aolp_png, label_txt, stem) for every ``stride``-th frame of one run,
    counted in order of measurement frame."""
    con = sqlite3.connect(exp_root / cfg_name / "stripGen_results.db")
    rows = con.execute(
        "SELECT measurement_frame, image_path_aolp, bbox_path FROM results "
        "WHERE random_seed=? ORDER BY measurement_frame", (seed,)).fetchall()
    con.close()
    for i, (_frame, aolp_rel, bbox_rel) in enumerate(rows):
        if i % stride:
            continue
        aolp = exp_root / aolp_rel
        bbox = exp_root / bbox_rel
        if aolp.exists() and bbox.exists():
            yield aolp, bbox, aolp.stem


def build(exp_root: Path, out: Path, frame_stride=3, train_seeds=2, val_seeds=1,
          rng_seed=0, link=False) -> dict:
    runs = _runs(exp_root)
    if not runs:
        raise SystemExit(f"no {RUN_GLOB}/stripGen_results.db under {exp_root}")
    run_keys = [(c, s) for c, seeds in runs.items() for s in seeds]
    split = plan_split(run_keys, val_seeds, train_seeds, rng_seed)

    if out.exists():
        shutil.rmtree(out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for split_name in ("train", "val"):
        for cfg_name, seed in split[split_name]:
            for aolp, bbox, stem in _aolp_and_label(exp_root, cfg_name, seed, frame_stride):
                dst_img = out / f"images/{split_name}/{stem}.png"
                if link:
                    dst_img.symlink_to(aolp.resolve())
                else:
                    shutil.copy(aolp, dst_img)
                (out / f"labels/{split_name}/{stem}.txt").write_text(
                    "\n".join(convert_label_file(bbox)) + "\n")
                counts[split_name] += 1

    # Ultralytics resolves train/val relative to `path`; an absolute path keeps
    # data.yaml usable from any working directory. Adjust it after moving the dataset.
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [strip]\n")
    manifest = {
        "counts": counts,
        "parameters": {"frame_stride": frame_stride, "train_seeds": train_seeds,
                       "val_seeds": val_seeds, "rng_seed": rng_seed},
        "split": {k: [list(t) for t in v] for k, v in split.items()},
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exp-root", type=Path, required=True,
                    help="folder containing the Exp_09_Polarized_OBB_* run folders")
    ap.add_argument("--out", type=Path, required=True,
                    help="output dataset folder (deleted and rebuilt)")
    ap.add_argument("--frame-stride", type=int, default=3)
    ap.add_argument("--train-seeds", type=int, default=2)
    ap.add_argument("--val-seeds", type=int, default=1)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    args = ap.parse_args()
    m = build(args.exp_root, args.out, args.frame_stride, args.train_seeds,
              args.val_seeds, args.rng_seed, args.link)
    print(f"train={m['counts']['train']} val={m['counts']['val']} -> {args.out}")


if __name__ == "__main__":
    main()
