"""Paired comparison on the same frames: frame-split checkpoints (trained on other
frames of these generation runs) against run-disjoint checkpoints (never saw these
runs), on ``test_full`` of the run-disjoint split minus the frames that are themselves
in the train or val subset of the frame-level split. Writes ``paired.csv`` and
``paired.json`` to ``--out``.

Needs the run-disjoint predictions ``ckpt_run_s{0,1,2}/pred_test_full.csv`` and the
frame-split checkpoints ``ckpt_frame_s{0,1,2}/csrnet_best.pth`` from
``run_disjoint.py``, and the experiment root (``--exp-root`` or ``EXP09_ROOT``) to read
the images.

Usage, from the repository root:

    python -m methods_comparison.run_disjoint_check.paired --exp-root <path/to/Exp_09>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from methods_comparison.csrnet_infer import CSRNetInfer
from methods_comparison.run_disjoint_check.run_disjoint import (
    FRAME_SPLITS, exp_root, generation_run_id, resolve,
)

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", default=None, help="Exp_09 folder (default: $EXP09_ROOT)")
    ap.add_argument("--ckpt-root", type=Path, default=HERE)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    root = exp_root(args.exp_root)

    frame = json.loads(FRAME_SPLITS.read_text())
    seen_frames = {e["image_path"] for n in ("train", "val") for e in frame[n]}
    seen_runs = {generation_run_id(e) for e in frame["train"]}
    base = pd.read_csv(args.ckpt_root / "ckpt_run_s0" / "pred_test_full.csv")
    d = base[~base.image_path.isin(seen_frames)].copy()
    d["run_in_frame_train"] = d.generation_run.isin(seen_runs)
    for s in range(3):
        d[f"run_s{s}"] = pd.read_csv(args.ckpt_root / f"ckpt_run_s{s}" / "pred_test_full.csv").set_index(
            "image_path").loc[d.image_path, "csrnet_pred"].to_numpy()
        inf = CSRNetInfer(args.ckpt_root / f"ckpt_frame_s{s}" / "csrnet_best.pth", preproc="train")
        d[f"frame_s{s}"] = [inf.predict_count(resolve(p, root))[0] for p in d.image_path]
    d = d.drop(columns=["csrnet_pred"])
    args.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out / "paired.csv", index=False)
    rng = np.random.default_rng(0)
    runs = d.generation_run.to_numpy()
    uniq = np.unique(runs)
    idx = {r: np.flatnonzero(runs == r) for r in uniq}
    out = {"n_frames": len(d), "n_runs": len(uniq), "n_excluded_identical": int(len(base) - len(d)),
           "runs_in_frame_train": int(d.groupby("generation_run").run_in_frame_train.first().sum())}
    for s in range(3):
        a = (d[f"frame_s{s}"] - d.gt_count).abs().to_numpy()
        b = (d[f"run_s{s}"] - d.gt_count).abs().to_numpy()
        diff = []
        for _ in range(2000):
            pick = np.concatenate([idx[r] for r in rng.choice(uniq, len(uniq))])
            diff.append(a[pick].mean() - b[pick].mean())
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[f"seed{s}"] = {"mae_frame_ckpt": round(a.mean(), 2), "mae_run_ckpt": round(b.mean(), 2),
                           "diff_frame_minus_run": round(a.mean() - b.mean(), 2),
                           "ci_run_bootstrap": [round(lo, 2), round(hi, 2)]}
    (args.out / "paired.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
