"""Metrics with bootstrap confidence intervals for every trained checkpoint of the
run-disjoint check.

Reads ``<ckpt-root>/ckpt_<split>_s<seed>/pred_test*.csv`` (written by
``run_disjoint.py eval``) and, as reference, the predictions of the original CSRNet
checkpoint on the frame-level test split (``results/reference_frame_split_csrnet.csv``,
the output of methods_comparison/run_eval.py, MAE 20.4). Writes ``evaluation.json`` and
``evaluation.csv`` to ``--out``.

Two confidence intervals for the MAE: a frame bootstrap (resample frames) and a cluster
bootstrap (resample generation runs, frames of one run stay together), because frames
of one simulation run are not independent.

Usage, from the repository root:

    python -m methods_comparison.run_disjoint_check.evaluate
    python -m methods_comparison.run_disjoint_check.evaluate --ckpt-root methods_comparison/run_disjoint_check/results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from methods_comparison.run_disjoint_check.run_disjoint import FRAME_SPLITS, generation_run_id

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REF = RESULTS / "reference_frame_split_csrnet.csv"
N_BOOT = 2000
REGIMES = ("low", "medium", "high")


def _ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def metrics(df: pd.DataFrame, seed: int = 0) -> dict:
    g = df.gt_count.to_numpy(float)
    p = df.pred.to_numpy(float)
    e = p - g
    rng = np.random.default_rng(seed)
    n = len(df)
    fb = np.array([np.abs(e[rng.integers(0, n, n)]).mean() for _ in range(N_BOOT)])
    runs = df.generation_run.to_numpy()
    uniq = np.unique(runs)
    idx = {r: np.flatnonzero(runs == r) for r in uniq}
    cb = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[r] for r in rng.choice(uniq, len(uniq))])
        cb.append(np.abs(e[pick]).mean())
    out = {
        "n": n, "n_runs": int(len(uniq)),
        "mae": round(float(np.abs(e).mean()), 2),
        "mae_ci_frame": _ci(fb), "mae_ci_run": _ci(cb),
        "rmse": round(float(np.sqrt((e ** 2).mean())), 2),
        "r": round(float(np.corrcoef(g, p)[0, 1]), 4),
        "slope": round(float(np.polyfit(g, p, 1)[0]), 3),
        "bias": round(float(e.mean()), 2),
        "pred_range": [int(p.min()), int(p.max())],
    }
    for reg in REGIMES:
        m = (df.density_regime == reg).to_numpy()
        er = np.abs(e[m])
        bb = [er[rng.integers(0, len(er), len(er))].mean() for _ in range(N_BOOT)]
        out[f"mae_{reg}"] = round(float(er.mean()), 2)
        out[f"mae_{reg}_ci"] = _ci(bb)
        out[f"bias_{reg}"] = round(float(e[m].mean()), 2)
        out[f"n_{reg}"] = int(m.sum())
    return out


def load_ref(path: Path = REF) -> pd.DataFrame:
    d = pd.read_csv(path)
    frame = json.loads(FRAME_SPLITS.read_text())["test"]
    gr = {(e["run_id"], e["frame_id"], e["gt_count"]): generation_run_id(e) for e in frame}
    d["generation_run"] = [gr[(r, f, c)] for r, f, c in zip(d.run_id, d.frame_id, d.gt_count)]
    return d.rename(columns={"csrnet_pred": "pred"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", type=Path, default=HERE,
                    help="folder holding ckpt_<split>_s<seed>/ (default: this folder)")
    ap.add_argument("--reference", type=Path, default=REF)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    res = {"reference_original_checkpoint_frame": metrics(load_ref(args.reference))}
    for f in sorted(args.ckpt_root.glob("ckpt_*_s*/pred_test*.csv")):
        d = pd.read_csv(f).rename(columns={"csrnet_pred": "pred"})
        key = f"{f.parent.name}/{f.stem.replace('pred_', '')}"
        res[key] = metrics(d)
        best = json.loads((f.parent / "best.json").read_text())
        res[key]["best_epoch"], res[key]["val_mae"] = best["epoch"], round(best["val_mae"], 2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(res, indent=2))
    rows = [{"model": k, **{c: v for c, v in m.items() if not isinstance(v, list)},
             "mae_ci_frame": m["mae_ci_frame"], "mae_ci_run": m["mae_ci_run"]}
            for k, m in res.items()]
    pd.DataFrame(rows).to_csv(args.out / "evaluation.csv", index=False)
    cols = ["model", "n", "mae", "mae_ci_frame", "mae_ci_run", "rmse", "r", "slope",
            "mae_low", "mae_medium", "mae_high", "bias_high"]
    print(pd.DataFrame(rows)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
