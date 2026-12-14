# Datasets: splits and layout

The simulation writes images, labels and a database per run folder (see
[annotations.md](annotations.md)). Training datasets are assembled from these in a
separate step. The repository contains two such paths, and they split the data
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
`image_path` (AoLP image, relative to the experiment root), `gt_count`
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

> **Note.** The paper describes a stratified 70 / 15 / 15 split by seed, frame and density
> level, with a YAML file that also carries reproducibility metadata. Neither path in this
> repository does that: path 1 is a per-run 60 / 20 / 20 split (300 / 100 / 100),
> path 2 a random 80 / 20 split, and `data.yaml` holds paths and class names only.
