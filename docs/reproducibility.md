# Reproducibility, archive and FAIR mapping

## Seeding

All stochastic choices of the simulation are drawn in one place:
`simulation/physics.py`, `pre_generate_strip_data`, which calls `random.seed(seed)` once
and then draws, strip by strip, width, length, height, spawn y position and the three
rotation angles. The spawn schedule that follows is a deterministic function of these
values. No other module of `simulation/` draws random numbers.

The seed comes from the runner (`--seed`), one Blender process per entry of
`simulation_run.seeds`. It is stored in the database column `random_seed` and in every
file name.

## What is and is not deterministic

With the same configuration file, seed, `.blend` file and Blender version:

- The pre-generated strip data and the spawn schedule are identical, because they
  depend only on Python's `random` module and the configuration.
- The physics bake, the renders and the derived values (densities, labels, AoLP) are
  expected to repeat on the same machine and software stack. Bullet and Cycles results
  can differ across Blender versions, CPU and GPU rendering, and hardware; the code makes
  no guarantee of pixel-identical output across platforms and this has not been tested.
- File names and the database `run_id` and `timestamp` columns differ between reruns,
  because they include the wall-clock time and a random UUID fragment
  ([annotations.md](annotations.md#file-naming)).

To regenerate a dataset, keep the archived configuration, the seed list, the Blender
version and the `.blend` file together.

## Configuration archive

Before starting the first seed, `run_simulation.py` copies the configuration file
unchanged to

```
<output_paths.db_output_path>/config_<YYYYmmdd_HHMMSS>.json
```

One copy is written per call of the runner, not per seed. Running Blender directly
without the runner writes no copy.

## SQLite database

`simulation/database.py`. One file, `stripGen_results.db`, in `output_paths.db_output_path`
(the key names a folder, not a file). Several runs with the same `db_output_path` append
to the same file. Table `results`, one row per (seed, measurement frame):

| Column | Type | Content |
|---|---|---|
| `run_id` | INTEGER | Auto-increment primary key (row id, not a run identifier) |
| `timestamp` | DATETIME | Insert time, SQLite `CURRENT_TIMESTAMP` (UTC) |
| `number_of_strips` | INTEGER | Configuration |
| `spawn_interval` | INTEGER | Configuration |
| `simulation_frames` | INTEGER | Configuration |
| `outlet_y_range` | TEXT | Configuration, Python tuple as string |
| `outlet_x_pos`, `outlet_z_pos` | REAL | Configuration |
| `belt_speed` | REAL | Configuration, length units per frame |
| `base_plate_dims` | TEXT | Configuration, tuple as string |
| `belt_start_x` | REAL | Configuration |
| `belt_stop_delay_frames` | INTEGER | `belt_stop_delay_frames_factor * spawn_interval` (stored, not used by the belt animation) |
| `spawn_clearance_radius`, `spawn_height_offset` | REAL | Configuration |
| `storage_x_offset_factor`, `storage_z_offset_factor` | REAL | Configuration |
| `measurement_frame` | INTEGER | Frame of this row |
| `measurement_box_center`, `measurement_box_dims` | TEXT | Configuration, tuples as strings |
| `random_seed` | INTEGER | Seed |
| `density_3d` | REAL | Volumetric density, see [pipeline.md](pipeline.md#volumetric-density) |
| `strips_inside_box_count` | INTEGER | Strips with non-zero volume inside the box |
| `density_2d` | REAL | Coverage fraction, see [pipeline.md](pipeline.md#projected-density) |
| `image_path_aolp` | TEXT | Path of the AoLP image |
| `bbox_path` | TEXT | Path of the label file |

Not stored: the strip size ranges, `max_tilt_degrees`, the hard-coded physics parameters,
the paths of the four analyzer images, and the analyzer angles. The archived
configuration copy and the code version cover the first three; the analyzer image paths
follow from `image_path_aolp` by the naming rule in [annotations.md](annotations.md).

**Path base.** `image_path_aolp` and `bbox_path` are relative to
`os.path.dirname(db_output_path)` (`simulation/rendering.py:179-183`). Without a trailing
slash this is the parent of the database folder, so paths start with the run folder name
(`<run_folder>/imgs/...`); this is the form `methods_comparison/data.py` expects. With a
trailing slash it is the database folder itself. `generate_configs.py` strips trailing
slashes.

A row is written only if the frame was processed without an exception; if the AoLP
computation fails, the row is written with `image_path_aolp` empty.

## Parameter sweeps and cluster runs

- `generate_configs.py` reads `config.json` and writes one file per combination of strip
  count (1000, 1250, 1500, 1750, 2000) and belt speed (-0.0075, -0.0125, -0.025, -0.05)
  to `configs/`. Each gets its own output folder,
  `<db_output_path>_strips<N>_speed<v>` with renders in its `imgs/` subfolder. The value
  lists are edited in the script.
- `generate_batch_scripts.py` writes one SLURM script per file in `configs/` to
  `batch_scripts/` (1 node, 8 tasks, 1 GPU, 48 GB, 1 h) and a `submit_all_jobs.sh` that
  submits them all. Each job runs `run_simulation.py` with its configuration, so the
  seeds of one configuration run in sequence and the configurations run in parallel as
  separate jobs. The committed `submit_all_jobs.sh` and the module lines in the
  templates are specific to the authors' cluster and need adapting.

The paper's sweep (5 strip counts x 4 belt speeds, five seeds each) was produced this way. Its hardware and run times are
in [compute.md](compute.md).

## FAIR mapping

The pipeline addresses the interoperability and reusability aspects of FAIR.

| Aspect | How the repository addresses it |
|---|---|
| Open formats | PNG images, plain-text labels, CSV point lists, SQLite database, JSON configuration. None needs proprietary software. |
| Standard conventions | Ultralytics directory layout and `data.yaml` for detection datasets; `x,y` CSV point lists as used by crowd-counting code. The oriented-box labels need a conversion for Ultralytics OBB training ([annotations.md](annotations.md#relation-to-the-ultralytics-formats)). |
| Provenance | Archived configuration per runner call; seed, configuration values and frame per database row; seed and frame in every file name. |
| Reuse and modification | All run parameters in one JSON file, hard-coded physics values listed with their source lines in [pipeline.md](pipeline.md#hard-coded-physical-parameters), license Apache 2.0. |

Findability and accessibility of the generated data are outside the code: the paper's
Code and Data Availability statement names the archive and access route.
