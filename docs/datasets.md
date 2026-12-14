# Datasets: splits and layout

The simulation writes images, labels and a database per run folder (see
[annotations.md](annotations.md)). Training datasets are assembled from these in a
separate step. The repository contains three such paths, and they split the data
differently.

## Path 1: CSRNet dataset of the method comparison

Used for the density-estimation and counting results in `methods_comparison/`.

### Split

`methods_comparison/data.py`, `build_splits`:

- Input: every `Exp_09_Polarized_OBB_*/stripGen_results.db` under the experiment root,
  one per configuration of the parameter sweep (20 in the paper's sweep).
- For each run folder, all database rows are shuffled with a single `random.Random(seed)`
  instance (folders processed in sorted order) and the first 25 are taken:
  5 to test, 5 to validation, 15 to training.
- With 20 run folders this gives **300 train / 100 val / 100 test** frames.
- The split is balanced per run folder. The density regime (`low` <= 220,
  `medium` <= 375, `high` above, by `strips_inside_box_count`) is stored with every entry
  for reporting but is not used for sampling.
- Because sampling happens within each run folder, frames of the same configuration, and
  possibly the same seed, appear in all three subsets.

The resulting split is committed as `methods_comparison/splits.json`. Each entry holds
`image_path` (AoLP image, stored as `Exp_09/<run folder>/imgs/...`, that is relative to
the parent of the experiment root), `gt_count`
(`strips_inside_box_count`), `density_regime`, `run_id` (run folder name) and `frame_id`.
The tests in `methods_comparison/tests/test_data.py` call `build_splits` with seed 42;
the seed used for the committed file is not recorded in it.

### Layout

`python3 -m methods_comparison.prepare_csrnet_dataset` (experiment root in the
environment variable `EXP09_ROOT`) materialises train and val:

```
methods_comparison/csrnet_data/
+-- images/
|   +-- train/<run_id>__<aolp_stem>.png        symlink to the AoLP image
|   +-- val/...
+-- points_annotations/
    +-- train/<run_id>__<aolp_stem>.csv        x,y in pixels
    +-- val/...
```

The run id is prefixed because the file stems are only unique within a run folder. The
label file for each AoLP image is found by removing `_aolp` from the stem and looking in
the run's `imgs/` folder. The test subset is not materialised; `methods_comparison/run_eval.py`
reads it from `splits.json` directly. `csrnet/train_csrnet.py` reads this layout through
`CSRNetDataset` (`root_dir/images/<split>`, `root_dir/points_annotations/<split>`).

### Run-disjoint check

`splits.json` is a frame-level split: 68 of the 69 generation runs (configuration and
seed) that contribute test frames also contribute training frames, and frames of one
run are strongly correlated. `methods_comparison/run_disjoint_check/` repeats the CSRNet
experiment with a split by generation run and compares both.

| | Frame-level split (`splits.json`) | Run-disjoint split (`splits_run_disjoint.json`) |
|---|---|---|
| Unit sampled per configuration | frames | generation runs, then frames |
| Runs per configuration | all 5 runs feed every subset | 3 train / 1 val / 1 test |
| Frames per configuration | 15 / 5 / 5 | 15 / 5 / 5, drawn from those runs |
| Frames in total | 300 / 100 / 100 | 300 / 100 / 100 |
| Runs in total | train, val and test share runs | 60 / 20 / 20, disjoint |
| Additional subset | none | `test_full`: all 33 frames of each of the 20 test runs, 660 frames |

`run_disjoint.py`, `build_run_disjoint_split`, processes the configurations in sorted
order with one `random.Random(0)`: it shuffles the sorted list of the five runs, assigns
the first three to train, the fourth to val and the fifth to test, and samples 15, 5 and
5 frames from the pooled frames of those runs. It stops if a configuration does not have
exactly five runs, and checks that no run appears in two subsets. Rebuilt from the
paper's corpus, it reproduces the committed `splits_run_disjoint.json` byte for byte.
Entries have the same fields and path form as `splits.json`.

```
export EXP09_ROOT=<path/to/Exp_09>
python -m methods_comparison.run_disjoint_check.run_disjoint split
python -m methods_comparison.run_disjoint_check.run_disjoint materialize --split run    # and --split frame
sh methods_comparison/run_disjoint_check/run_chain.sh       # train + eval, seeds 0, 1, 2, both splits
python -m methods_comparison.run_disjoint_check.evaluate    # evaluation.json / .csv
python -m methods_comparison.run_disjoint_check.paired      # paired.json / .csv
```

Training follows `csrnet/train_csrnet.py` (Adam, learning rate 1e-5, batch 16,
100 epochs, summed MSE, checkpoint with the best validation MAE kept), with a fixed
training seed. Checkpoints and materialised datasets stay in `ckpt_<split>_s<seed>/` and
`csrnet_data_<split>/` and are not part of the repository. `results/` holds what the
reported numbers are computed from: per checkpoint the training log, the best epoch and
the test predictions (`results/ckpt_<split>_s<seed>/`), the predictions of the original
checkpoint on the frame-level test split (`reference_frame_split_csrnet.csv`), the
metrics with frame and cluster (run) bootstrap confidence intervals (`evaluation.*`,
reproducible from `results/` with `evaluate --ckpt-root methods_comparison/run_disjoint_check/results`),
and the paired comparison of frame-split and run-disjoint checkpoints on the 573 frames
of `test_full` that are not in the frame-level train or val subsets (`paired.*`; needs
the frame-split checkpoints).

Rerunning `evaluate` on `results/` reproduces `evaluation.json` exactly. Rerunning
`paired` with the same checkpoints on the same machine (Apple MPS) changed one frame-split
prediction by one strip and one confidence bound in `paired.json` by 0.01; GPU inference
is not guaranteed to be bit-identical.

## Path 2: notebook datasets for YOLO and CSRNet

`AnnotationPreprocessing.ipynb` builds a dataset from a single run folder.

### Split

Section "Train/Test Split and File Copying": `sklearn.model_selection.train_test_split`
with `test_size=0.2, random_state=42` over all database rows, that is a random
**80 % train / 20 % val** split without a test subset and without stratification.

### Layout

Ultralytics directory convention, with the CSV points added in a parallel tree:

```
<run_folder>/dataset/
+-- data.yaml
+-- images/
|   +-- train/<base>_aolp.png
|   +-- val/...
+-- labels/
|   +-- train/<base>_aolp.txt        copy of <base>.txt, renamed to match the image
|   +-- val/...
+-- points_annotations/
    +-- train/<base>_aolp.csv
    +-- val/...
```

`data.yaml` contains only

```yaml
path: <run_folder>/dataset
train: images/train
val: images/val
nc: 1
names: [strip]
```

`path` is absolute and must be adjusted when the dataset is moved, for example to a
cluster.

### Current limitations of the notebook

- The copy cell derives the label path from a database column `image_path`. The current
  schema ([reproducibility.md](reproducibility.md#sqlite-database)) has no such column;
  the label path is in `bbox_path`. The cell needs that adjustment before it runs against
  databases written by the current code.
- The labels are copied unchanged. For Ultralytics YOLO-OBB training they first have to
  be converted to the corner-point format (see
  [annotations.md](annotations.md#relation-to-the-ultralytics-formats)).
- `yolo/modelTrainYolo.py` trains an axis-aligned YOLO11s detector
  (`yolo11s.pt`, 100 epochs, 512 px, batch 16) from such a `data.yaml`; its dataset path
  is hard-coded at the top of the script.

## Path 3: YOLO-OBB dataset of the oriented detector

Used for the YOLO11s-OBB detector reported in the paper (440 training and 220 validation
frames, one seed per configuration held out).

### Usage

```
python -m yolo.build_obb_dataset --exp-root <path/to/Exp_09> --out <dataset_dir>
python -m yolo.train_obb --data <dataset_dir>/data.yaml --scale s --epochs 100
```

`--exp-root` is the folder that holds the `Exp_09_Polarized_OBB_*` run folders. The
output folder is deleted and rebuilt. `--link` symlinks the AoLP images instead of
copying them. The other options and their defaults are `--frame-stride 3`,
`--train-seeds 2`, `--val-seeds 1` and `--rng-seed 0`.

### Split

`yolo/build_obb_dataset.py`, `plan_split`:

- Unit of assignment: a generation run, that is one configuration and one seed. Every
  frame of a run goes to the same subset, so near-duplicate frames of one simulation
  cannot be in both training and validation.
- Each of the 20 configurations of the sweep has 5 seeds (7, 44, 70, 99, 152) and
  33 measurement frames per seed (350 to 1950 in steps of 50).
- Configurations are processed in sorted order. A single `random.Random(0)` shuffles the
  sorted seed list of each configuration in turn; the first shuffled seed goes to
  validation, the next two to training, and the remaining two seeds are not used.
- Of every selected run, every third measurement frame in frame order is taken, that is
  11 frames (350, 500, ..., 1850).
- This gives 20 x 2 x 11 = **440 training** and 20 x 1 x 11 = **220 validation** frames
  from 40 and 20 runs. There is no test subset.

`split_manifest.json` in the output folder lists the (configuration, seed) pairs of both
subsets and the parameters used. Rebuilt from the paper's corpus with the defaults, the
script reproduces the split and the label files of the paper's dataset exactly.

### Layout

Ultralytics OBB convention:

```
<dataset_dir>/
+-- data.yaml                     path (absolute), train, val, nc: 1, names: [strip]
+-- split_manifest.json
+-- images/train/<base>_aolp.png  AoLP image
+-- images/val/...
+-- labels/train/<base>_aolp.txt  class x1 y1 x2 y2 x3 y3 x4 y4, normalised
+-- labels/val/...
```

The label conversion is described in
[annotations.md](annotations.md#relation-to-the-ultralytics-formats).

### Training settings of the paper's detector

`yolo/train_obb.py` trains `yolo11{scale}-obb.pt` with image size 512, batch 16,
`seed=0` and the Ultralytics defaults otherwise. The paper's detector is the
`last.pt` checkpoint after epoch 15 of a run started with `--epochs 100`; the run was
stopped after that epoch. Because the learning-rate schedule depends on the configured
number of epochs, a run with `--epochs 15` is not the same training. The paper reports
metrics at the Ultralytics default of 300 detections per image and, separately, with
the limit raised (`max_det=1500` in the evaluation) because the densest frames contain
up to 660 strips.

## Which path the paper's numbers come from

The paper's Appendix B lists the training and evaluation settings; this page holds the
dataset builders and split files behind them.

- CSRNet count errors (frame-level split) and the run-disjoint check: path 1.
- YOLO11s-OBB detector (440 training, 220 validation frames): path 3.
- Axis-aligned YOLO11 sweep over five model scales (576 training, 144 validation
  images): no script in this repository rebuilds this dataset. Path 2 produces a split of
  the same 80 / 20 ratio, but from a single run folder.
