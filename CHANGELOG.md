# Changelog

## 2026-12-14: OBB dataset builder, Fig. 1D check, example dataset, run-disjoint check

- `yolo/obb_convert.py` converts the six-field oriented-box labels to the Ultralytics
  OBB corner format. `yolo/build_obb_dataset.py` builds the run-disjoint AoLP dataset of
  the paper's YOLO11s-OBB detector (440 train / 220 val frames, one seed per
  configuration held out); `yolo/train_obb.py` trains on it. Paths are command-line
  arguments. Tests in `yolo/tests/`. Documented in `docs/datasets.md` (path 3).
- `methods_comparison/make_fig2_multiformat.py` draws the paper's Fig. 1 and computes
  the density-map self-consistency check of panel D (reflective boundary handling;
  `--check-only` prints the statistic). The CSRNet training targets keep zero padding.
  Documented in `docs/annotations.md`; the earlier note that the residual is computed
  nowhere in the repository is removed.
- `examples/sample_dataset/`: eight synthetic frames (AoLP and four analyzer images,
  six-field labels, trimmed database, run configurations) from three runs of two
  configurations, with derived Ultralytics OBB labels, point CSV files and CSRNet
  density maps. `examples/make_sample_dataset.py` builds it from a full corpus and
  regenerates the derived files. `.gitignore` keeps the example's database and
  configuration files.
- `methods_comparison/run_disjoint_check/`: CSRNet trained and evaluated on a split by
  generation run (3/1/1 runs per configuration, again 300/100/100 frames, plus
  `test_full` with all 33 frames of each test run) and compared with the frame-level
  split of `splits.json`. Scripts, the split file and the result tables (predictions,
  training logs, metrics with bootstrap intervals, paired comparison) are included;
  checkpoints are not. The experiment root is a command-line argument or `EXP09_ROOT`.
  Documented in `docs/datasets.md`.

## 2026-12-14: Documentation of pipeline, file formats and datasets

New folder `docs/` with the software and data details that accompany the paper
(its Appendix A): `pipeline.md` (components, setup and analysis phases, density and
AoLP computation, hard-coded physics parameters), `annotations.md` (file naming,
oriented-box labels, CSV points, density maps), `datasets.md` (CSRNet and notebook
splits and layouts) and `reproducibility.md` (seeding, configuration archive, SQLite
schema, cluster sweeps, FAIR mapping). The pages describe the code as it is and mark
where the paper's description differs. README links to `docs/`. No code changes.

## 2026-11-27: CSRNet inference preprocessing fixed

`methods_comparison/csrnet_infer.py` fed the network grayscale input without the
ImageNet normalization used in training (`csrnet/train_csrnet.py`:
`ToTensor` + `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`).
With the trained checkpoint this compressed the count predictions to roughly
300 to 380 strips regardless of the true count.

- `CSRNetInfer` now uses the training preprocessing by default (`preproc="train"`).
  `preproc="legacy"` keeps the old path only to reproduce earlier numbers.
- New method `CSRNetInfer.preprocess()`; `qualitative_synth.py` uses it instead of
  its own grayscale transform.
- Regression test `test_preprocess_matches_training_pipeline` checks that the
  inference input equals the training input.

All CSRNet counts, density-regime errors, late-fusion results and temporal
consistency values produced with this repository before this change were
computed with the faulty preprocessing. On the 100-frame synthetic test split the
CSRNet MAE changes from 121.3 to 20.4 strips.
