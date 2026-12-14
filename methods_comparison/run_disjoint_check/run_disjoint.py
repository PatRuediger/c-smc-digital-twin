"""Run-disjoint CSRNet check: split, materialise, train, evaluate.

A *generation run* is one Blender simulation: one configuration folder of Exp_09
(strip count x belt speed) and one random seed, i.e. the file prefix
``<timestamp>_<batch>_seed<N>``. Exp_09 holds 20 configurations x 5 runs x 33 frames.
The frame-level split of the method comparison (methods_comparison/splits.json,
``data.build_splits``) draws 15/5/5 frames per *configuration*, so test frames share
their generation run with training frames (68 of the 69 test runs also appear in
train).

The run-disjoint split assigns whole runs: per configuration 3 runs to train, 1 to val
and 1 to test, then draws 15/5/5 frames from them (the same sizes, 300/100/100).
``test_full`` additionally holds all 33 frames of every test run (660 frames).

Image paths in both split files are stored as ``Exp_09/<run folder>/imgs/...``, as in
methods_comparison/splits.json, and resolved against the experiment root given by
``--exp-root`` or the environment variable ``EXP09_ROOT``.

Outputs stay inside this folder: ``splits_run_disjoint.json``, ``csrnet_data_<split>/``
(materialised datasets) and ``ckpt_<split>_s<seed>/`` (checkpoint, training log,
predictions). methods_comparison/results.csv and checkpoints/ are not touched.

Usage, from the repository root:

    export EXP09_ROOT=<path/to/Exp_09>
    python -m methods_comparison.run_disjoint_check.run_disjoint split
    python -m methods_comparison.run_disjoint_check.run_disjoint materialize --split run
    python -m methods_comparison.run_disjoint_check.run_disjoint train --split run --seed 0
    python -m methods_comparison.run_disjoint_check.run_disjoint eval --split run --seed 0

``--split frame`` uses methods_comparison/splits.json instead. run_chain.sh runs
training and evaluation for both splits and three training seeds.
"""
import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from methods_comparison.data import _read_run

HERE = Path(__file__).resolve().parent
FRAME_SPLITS = HERE.parent / "splits.json"   # frame-level split, read only
RUN_SPLITS = HERE / "splits_run_disjoint.json"
PATH_PREFIX = "Exp_09"                       # first component of stored image paths

_RUN_RE = re.compile(r"(\d{8}_\d{6}_[0-9a-f]{8}_seed\d+)_frame\d+")


def exp_root(arg: str | None = None) -> Path:
    """Experiment root from the argument or EXP09_ROOT."""
    value = arg or os.environ.get("EXP09_ROOT")
    if not value:
        raise SystemExit("experiment root missing: pass --exp-root or set EXP09_ROOT")
    return Path(value)


def to_stored(path: Path, root: Path) -> str:
    """Absolute image path -> stored form ``Exp_09/<relative path>``."""
    return f"{PATH_PREFIX}/{Path(path).relative_to(root).as_posix()}"


def resolve(stored: str, root: Path) -> Path:
    """Stored image path -> absolute path under ``root``."""
    p = Path(stored)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == PATH_PREFIX:
        p = Path(*p.parts[1:])
    return root / p


def generation_run_id(entry: dict) -> str:
    """Configuration folder + simulation prefix, e.g. 'Exp_09_..._speedneg005/20251125_..._seed7'."""
    m = _RUN_RE.search(Path(entry["image_path"]).name)
    if m is None:
        raise ValueError(f"no generation run in {entry['image_path']}")
    return f"{entry['run_id']}/{m.group(1)}"


def run_overlap(splits: dict) -> dict[tuple[str, str], set[str]]:
    """Generation runs shared between any two of train/val/test (empty = disjoint)."""
    names = [n for n in ("train", "val", "test") if n in splits]
    runs = {n: {generation_run_id(e) for e in splits[n]} for n in names}
    if "test_full" in splits:
        runs["test"] = runs.get("test", set()) | {generation_run_id(e) for e in splits["test_full"]}
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = runs[a] & runs[b]
            if shared:
                out[(a, b)] = shared
    return out


def assert_run_disjoint(splits: dict) -> None:
    ov = run_overlap(splits)
    if ov:
        msg = ", ".join(f"{a}/{b}: {len(s)}" for (a, b), s in ov.items())
        raise AssertionError(f"split is not run-disjoint ({msg} shared generation runs)")


def build_run_disjoint_split(root: Path, seed: int = 0) -> dict:
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": [], "test_full": []}
    for db_path in sorted(root.glob("Exp_09_Polarized_OBB_*/stripGen_results.db")):
        by_run: dict[str, list[dict]] = defaultdict(list)
        for row in _read_run(db_path, root):
            e = asdict(row)
            e["image_path"] = to_stored(e["image_path"], root)
            by_run[generation_run_id(e)].append(e)
        runs = sorted(by_run)
        if len(runs) != 5:
            raise RuntimeError(f"{db_path.parent.name}: {len(runs)} generation runs, expected 5")
        rng.shuffle(runs)
        train_runs, val_run, test_run = runs[:3], runs[3], runs[4]
        pool_train = sorted((e for r in train_runs for e in by_run[r]), key=lambda e: e["image_path"])
        pool_val = sorted(by_run[val_run], key=lambda e: e["image_path"])
        pool_test = sorted(by_run[test_run], key=lambda e: e["image_path"])
        out["train"].extend(rng.sample(pool_train, 15))
        out["val"].extend(rng.sample(pool_val, 5))
        out["test"].extend(rng.sample(pool_test, 5))
        out["test_full"].extend(pool_test)
    assert_run_disjoint(out)
    return out


def _splits_file(split: str) -> Path:
    return {"frame": FRAME_SPLITS, "run": RUN_SPLITS}[split]


def _data_root(split: str) -> Path:
    return HERE / f"csrnet_data_{split}"


def _ckpt_dir(split: str, seed: int) -> Path:
    return HERE / f"ckpt_{split}_s{seed}"


def cmd_split(args) -> None:
    s = build_run_disjoint_split(exp_root(args.exp_root), seed=args.seed)
    RUN_SPLITS.write_text(json.dumps(s, indent=2))
    print({k: len(v) for k, v in s.items()}, "->", RUN_SPLITS)


def cmd_materialize(args) -> None:
    from methods_comparison import prepare_csrnet_dataset as prep
    root = exp_root(args.exp_root)
    splits = json.loads(_splits_file(args.split).read_text())
    prep.OUT_ROOT = _data_root(args.split)   # never the shared csrnet_data/
    for name in ("train", "val"):
        entries = [{**e, "image_path": str(resolve(e["image_path"], root))} for e in splits[name]]
        prep._materialize_split(entries, name)


def cmd_train(args) -> None:
    """Same protocol as csrnet/train_csrnet.py (Adam 1e-5, batch 16, 100 epochs,
    MSE sum, best val MAE kept), but with a training seed and own paths."""
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from csrnet.csrnet_dataset import CSRNetDataset
    from csrnet.csrnet_model import CSRNet
    from methods_comparison.csrnet_infer import IMAGENET_MEAN, IMAGENET_STD

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    tx = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    root = str(_data_root(args.split))
    tr = CSRNetDataset(root_dir=root, split="train", transform=tx)
    va = CSRNetDataset(root_dir=root, split="val", transform=tx)
    tr.image_files.sort()
    va.image_files.sort()
    g = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(tr, batch_size=16, shuffle=True, num_workers=0, generator=g)
    vl = DataLoader(va, batch_size=16, shuffle=False, num_workers=0)
    model = CSRNet().to(device)
    crit = nn.MSELoss(reduction="sum").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    out = _ckpt_dir(args.split, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "train_log.csv"
    with log.open("w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_mae", "seconds"])
    best = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        model.eval()
        err = 0.0
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(device)).sum(dim=(1, 2, 3)).cpu()
                err += (p - y.sum(dim=(1, 2, 3))).abs().sum().item()
        mae = err / len(va)
        with log.open("a", newline="") as f:
            csv.writer(f).writerow([ep, loss_sum / len(tl), mae, round(time.time() - t0, 1)])
        if mae < best:
            best = mae
            torch.save(model.state_dict(), out / "csrnet_best.pth")
            (out / "best.json").write_text(json.dumps({"epoch": ep, "val_mae": mae}))
        print(f"ep {ep} loss {loss_sum / len(tl):.1f} val_mae {mae:.2f} best {best:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def cmd_eval(args) -> None:
    from methods_comparison.csrnet_infer import CSRNetInfer
    root = exp_root(args.exp_root)
    splits = json.loads(_splits_file(args.split).read_text())
    ckpt = _ckpt_dir(args.split, args.seed) / "csrnet_best.pth"
    inf = CSRNetInfer(ckpt, preproc="train")
    for name in [n for n in ("test", "test_full") if n in splits]:
        out = _ckpt_dir(args.split, args.seed) / f"pred_{name}.csv"
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "run_id", "generation_run", "frame_id", "gt_count",
                        "density_regime", "csrnet_pred"])
            for e in splits[name]:
                c, _ = inf.predict_count(resolve(e["image_path"], root))
                w.writerow([e["image_path"], e["run_id"], generation_run_id(e), e["frame_id"],
                            e["gt_count"], e["density_regime"], c])
        print(name, len(splits[name]), "->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp-root", default=None, help="Exp_09 folder (default: $EXP09_ROOT)")
    for c in ("materialize", "train", "eval"):
        p = sub.add_parser(c)
        p.add_argument("--split", choices=["frame", "run"], required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--exp-root", default=None, help="Exp_09 folder (default: $EXP09_ROOT)")
    a = ap.parse_args()
    {"split": cmd_split, "materialize": cmd_materialize, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
