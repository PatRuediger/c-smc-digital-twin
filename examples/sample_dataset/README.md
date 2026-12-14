# Example dataset

Eight synthetic measurement frames from the paper's Exp_09 parameter sweep, with
oriented-box, point and density-map labels. The set is small enough to keep in the
repository and large enough to run the dataset builders, the density-map code and the
Fig. 1 script end to end. It contains no real camera frames.

## Content

| Run folder | Strips | Belt speed | Seed | Measurement frames | Labelled strips |
|---|---|---|---|---|---|
| `Exp_09_Polarized_OBB_strips2000_speedneg00075` | 2000 | -0.0075 | 7 | 350, 850, 950, 1350, 1950 | 116, 306, 352, 493, 693 |
| `Exp_09_Polarized_OBB_strips2000_speedneg00075` | 2000 | -0.0075 | 44 | 950 | 301 |
| `Exp_09_Polarized_OBB_strips1000_speedneg005` | 1000 | -0.05 | 7 | 650, 1550 | 232, 47 |

By the density regimes of `methods_comparison/data.py` (low <= 220, medium <= 375,
high above, by `strips_inside_box_count`) these are 2 low, 4 medium and 2 high frames.
The five seed-7 frames of the first run folder are those shown in panels B and C of the
paper's Fig. 1. `manifest.csv` lists every frame with its parameters, label count and
density-map integral.

```
sample_dataset/
+-- manifest.csv
+-- Exp_09/                                    same layout as a simulation output
|   +-- <run folder>/
|       +-- stripGen_results.db                rows of the frames above only
|       +-- config_<timestamp>.json            run configuration
|       +-- imgs/<base>.txt                    six-field oriented-box labels
|       +-- imgs/polarization_output/
|           +-- aolp/<base>_aolp.png           AoLP image
|           +-- polar_000/<base>_pol000.png    analyzer images, 0/45/90/135 degrees
|           +-- polar_045/ polar_090/ polar_135/
+-- annotations/                               derived, keyed by the AoLP stem
    +-- obb/<base>_aolp.txt                    Ultralytics OBB corner labels
    +-- points/<base>_aolp.csv                 strip centres in pixels, header x,y
    +-- density/<base>_aolp.npy                64 x 64 float32 CSRNet target
```

The file formats are described in [docs/annotations.md](../../docs/annotations.md). All
images are 512 x 512 px; every frame carries the AoLP image and all four analyzer
images.

## Provenance

The frames were copied from the paper's corpus by `examples/make_sample_dataset.py`,
which holds the selection. Files were copied unchanged with three exceptions: the
databases keep only the rows of the selected frames, the `output_paths` entries of the
run configurations were replaced by relative paths, and the PNG text, EXIF and time
chunks (which Blender fills with the path of the scene file and the render date) were
removed; the image data are byte-identical.

The files under `annotations/` and `manifest.csv` are derived with the repository's own
code: `yolo/obb_convert.py` for the corner labels, the point format of
`methods_comparison/prepare_csrnet_dataset.py` for the CSV files, and
`csrnet.csrnet_dataset.CSRNetDataset` for the density maps (sigma 4, zero padding,
8 x 8 block sum, the target CSRNet is trained on). Because of the zero padding and
because points that share a pixel count once, a map's integral is below the label count
(`density_map_sum` against `n_labels` in `manifest.csv`); see
[docs/annotations.md](../../docs/annotations.md#gaussian-density-maps).

To regenerate the derived files from the frames in this folder, run from the
repository root (needs numpy, scipy, pandas, Pillow and torch):

```
python -m examples.make_sample_dataset
```

The output is deterministic. With `--exp-root <path/to/Exp_09>` the script first copies
the frames again from a full corpus.

## Licence

Apache License 2.0, as the rest of the repository (see [LICENSE](../../LICENSE)).

## Using it

All commands run from the repository root. Each script that takes an experiment root
accepts `examples/sample_dataset/Exp_09`.

Regenerate the paper's Fig. 1 (panels A and D then show only the eight sample frames):

```
python -m methods_comparison.make_fig2_multiformat \
    --exp-root examples/sample_dataset/Exp_09 --out fig1_sample.pdf
```

Run the density-map self-consistency check of Fig. 1D on the sample:

```
python -m methods_comparison.make_fig2_multiformat \
    --exp-root examples/sample_dataset/Exp_09 --check-only
```

Build a YOLO-OBB dataset (with `--frame-stride 1`, since each run holds only a few
frames; one run of the strips2000 configuration goes to training, the other two runs
to validation):

```
python -m yolo.build_obb_dataset --exp-root examples/sample_dataset/Exp_09 \
    --out obb_sample --frame-stride 1
```

The resulting `obb_sample/data.yaml` can be passed to `yolo/train_obb.py --smoke`, or
used to evaluate a trained YOLO11-OBB model with Ultralytics
(`YOLO(<weights>).val(data="obb_sample/data.yaml", imgsz=512, max_det=1500)`). No
trained weights are part of the repository.

Load an image with its labels for density estimation:

```python
import numpy as np, pandas as pd
stem = "20251125_134140_16517bfd_seed7_frame0950_aolp"
points = pd.read_csv(f"examples/sample_dataset/annotations/points/{stem}.csv")
density = np.load(f"examples/sample_dataset/annotations/density/{stem}.npy")
print(len(points), density.shape, density.sum())   # 352 (64, 64) about 346.2
```

To run CSRNet inference on the AoLP images, pass them to
`methods_comparison.csrnet_infer.CSRNetInfer(<checkpoint>).predict_count(<png>)` with a
checkpoint trained by `csrnet/train_csrnet.py`; the comparison with `n_labels` in
`manifest.csv` gives the count error.
