"""Train a YOLO11-OBB detector on a dataset built by yolo/build_obb_dataset.py.

Usage, from the repository root:

    python -m yolo.train_obb --data <dataset_dir>/data.yaml --scale s --smoke
    python -m yolo.train_obb --data <dataset_dir>/data.yaml --scale s --epochs 100

``--smoke`` runs one epoch with batch 4 to check the setup. Results go to
``<dataset_dir>/runs/obb_11<scale>/{smoke,train}`` unless ``--project`` is given.
See docs/datasets.md for the settings behind the paper's oriented detector.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def _default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="data.yaml of the OBB dataset")
    ap.add_argument("--scale", default="s", choices=["n", "s", "m", "l", "x"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="Ultralytics device string; default: cuda, mps or cpu")
    ap.add_argument("--project", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, batch 4, to check the setup")
    args = ap.parse_args()
    epochs, batch = (1, 4) if args.smoke else (args.epochs, args.batch)
    project = args.project or args.data.resolve().parent / "runs" / f"obb_11{args.scale}"

    model = YOLO(f"yolo11{args.scale}-obb.pt")
    model.train(
        data=str(args.data), epochs=epochs, imgsz=512, batch=batch,
        device=args.device or _default_device(), seed=0, project=str(project),
        name="smoke" if args.smoke else "train", exist_ok=True, plots=True)


if __name__ == "__main__":
    main()
