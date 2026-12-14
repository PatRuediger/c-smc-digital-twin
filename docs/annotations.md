# Annotations and output files

## Files per measurement frame

For every measurement frame the analysis phase writes six files: four analyzer images,
one AoLP image and one label file. With `R` = `output_paths.render_output_path`:

```
R/
+-- <base>.txt                                   oriented-box labels
+-- polarization_output/
    +-- polar_000/<base>_pol000.png              analyzer at 0 degrees
    +-- polar_045/<base>_pol045.png              analyzer at 45 degrees
    +-- polar_090/<base>_pol090.png              analyzer at 90 degrees
    +-- polar_135/<base>_pol135.png              analyzer at 135 degrees
    +-- aolp/<base>_aolp.png                     AoLP, see pipeline.md
```

The label file and the images sit in different folders but share the base name, which is
how they are matched.

## File naming

`<base>` is built in `simulation/rendering.py:54-56,69` as

```
<YYYYmmdd_HHMMSS>_<batch>_seed<seed>_frame<NNNN>
```

| Part | Meaning |
|---|---|
| `YYYYmmdd_HHMMSS` | Local wall-clock time when the analysis phase of this Blender process started |
| `<batch>` | First 8 hex characters of a random UUID4, one per Blender process |
| `seed<seed>` | The run seed |
| `frame<NNNN>` | The measurement frame, zero-padded to four digits |

Example: `20251125_114933_d323be2f_seed7_frame1850_aolp.png`.

Timestamp and batch id are not derived from the seed. Rerunning the same configuration
and seed therefore produces new file names even where the content is reproduced; see
[reproducibility.md](reproducibility.md#what-is-and-is-not-deterministic).

## Oriented-box labels

`simulation/annotation.py`, `generate_yolo_annotations_from_box`. One plain-text line per
strip, space-separated:

```
<class> <x_c> <y_c> <l> <w> <theta>
```

| Field | Definition |
|---|---|
| `class` | Always `0` (strip) |
| `x_c`, `y_c` | Centre of the strip's axis-aligned footprint after clipping to the measurement box, normalised by the box's x and y size. `y_c` is flipped (`1 - y`) so that it runs top-down like image rows. |
| `l` | Length of the strip's local x axis (long axis) projected onto the xy plane, divided by the box's x size |
| `w` | Length of the strip's local y axis projected onto the xy plane, divided by the box's y size |
| `theta` | In-plane angle of the long axis in radians, wrapped to [-pi/2, pi/2]. It is the negated camera-plane angle that drives the shader, so its sign is mirrored relative to the AoLP. |

Selection: a strip is labelled if its vertical (z) span overlaps the box's z span and its
clipped footprint has positive area in x and y. Strips entirely outside the box footprint
drop out at that second test.

Clamping: the footprint corners are clamped to [0, 1] before the centre is taken, so for
a strip that crosses the box edge the centre moves inside the box. `l` and `w` are not
clamped.

Because the image is an orthographic top-down view framed on the box (see
[pipeline.md](pipeline.md#camera-and-polarization-rendering)), normalised box
coordinates and normalised image coordinates coincide when the box is square, as in
`config.example.json`.

### Relation to the Ultralytics formats

The six-field line above is a centre-size-angle description. It is not the Ultralytics
YOLO-OBB label format, which expects the class followed by four normalised corner points
(`class x1 y1 x2 y2 x3 y3 x4 y4`). Training a YOLO-OBB model with Ultralytics therefore
needs a conversion from these labels to corner points. `yolo/obb_convert.py` does this
(corners clamped to [0, 1], angle used as stored); `yolo/build_obb_dataset.py` applies it
when it builds an OBB dataset (see [datasets.md](datasets.md#path-3-yolo-obb-dataset-of-the-oriented-detector)).
For axis-aligned detection the first five fields would have to be replaced by the
axis-aligned footprint. Both conversions must respect the y flip and the angle sign
described above.

## Per-strip attributes

During a run each strip's pre-generated values (width, length, height, spawn position,
initial rotation, planned and actual spawn frame) are held in `StripData` objects
(`simulation/config.py`) and the scheduler prints delayed spawns to the log. They are not
written to the label files or the database. Code that needs them as training targets has
to export them from `StripDroppingSimulation.strip_data_list`.

## Point annotations (CSV)

For density estimation the oriented-box labels are reduced to strip centres. Two scripts
do this:

| Script | Used for | Coordinates | Empty frames |
|---|---|---|---|
| `methods_comparison/prepare_csrnet_dataset.py` | CSRNet dataset of the paper's comparison | `x_c * 512`, `y_c * 512` as floats with four decimals; the resolution is fixed to 512 in the script | CSV with header only |
| `AnnotationPreprocessing.ipynb`, section "Point Annotations for CSRNet" | Datasets built with the notebook | `int(x_c * W)`, `int(y_c * H)` with `W`, `H` read from the image | no CSV written |

Both write one CSV per image, named like the image with extension `.csv`, with header
`x,y` and one row per strip in pixel coordinates (origin top-left).

## Gaussian density maps

Density maps are not stored. `csrnet/csrnet_dataset.py`, `CSRNetDataset.generate_density_map`,
builds them on the fly from the CSV points each time a sample is loaded:

1. **Point map.** A zero array of image size; for each point with `0 <= x < W` and
   `0 <= y < H` the pixel `[int(y), int(x)]` is set to 1. Two points falling into the
   same pixel give a single 1.
2. **Gaussian filter.** `scipy.ndimage.gaussian_filter(..., sigma=4, mode='constant')`.
   `sigma` is a constructor argument of `CSRNetDataset` (default 4); `csrnet/train_csrnet.py`
   uses the default. SciPy truncates the kernel at 4 sigma and normalises it to unit sum.
   With `mode='constant'` the area outside the image is treated as zero, so the part of a
   kernel that falls outside the image is lost.
3. **Downsampling.** Block sum over 8 x 8 pixels to `(H // 8, W // 8)`, matching
   CSRNet's output stride. Summation preserves the integral inside the covered area; for
   512 x 512 inputs the output is 64 x 64.

As a consequence the integral of a training density map equals the number of annotated
points minus (a) points that share a pixel and (b) the kernel mass of points within about
4 sigma (16 px) of the image border that falls outside. `AnnotationPreprocessing.ipynb`
visualises a full-resolution map for one random image.

### Self-consistency check (paper Fig. 1D)

`methods_comparison/make_fig2_multiformat.py` computes the check reported in panel D of
the paper's Fig. 1 (mean residual -0.29 %, standard deviation 0.39 %, almost all frames
within 2 %). For an evenly strided sample of about 800 labelled frames over all run
folders it

1. takes the strip centres `(x_c * 512, y_c * 512)` from the label files,
2. rounds each to the nearest pixel of a 512 x 512 map; coincident points add up,
3. applies `gaussian_filter(..., sigma=4, mode='reflect')`,
4. reports `(sum(map) - N) / N` in percent, with `N` the number of label lines.

Reflective boundary handling conserves the integral, so this check tests the conversion
from points to density, not the training targets. **The training targets use zero
padding** (`mode='constant'`, see the Gaussian filter step at the start of this section)
together with truncated coordinates and non-accumulating points; their integral is
lower for frames with strips near the border, as described above.
The negative residual of the check comes entirely from strip centres that round to
pixel 512, one past the last row or column, and are therefore dropped; this happens for
strips whose clamped centre lies on the box border. On a strided quarter of the corpus,
the drops explain the residual of every frame to within float32 precision.

```
python -m methods_comparison.make_fig2_multiformat --exp-root <path/to/Exp_09> --check-only
python -m methods_comparison.make_fig2_multiformat --exp-root <path/to/Exp_09> --out fig1.pdf
```

`--check-only` prints the statistic (`n`, mean, standard deviation, range, share within
2 %) without drawing the figure; `--sample-size` changes the sample size. Run on the
paper's corpus it gives n = 789, mean -0.291 %, standard deviation 0.395 %, and 99.5 %
of the frames within 2 %. The full figure also needs the frames of panels B and C, which
are part of the example dataset (`examples/sample_dataset/`).
