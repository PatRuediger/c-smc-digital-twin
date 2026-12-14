# Pipeline: components and phases

## Components

| File | Runs in | Role |
|---|---|---|
| `run_simulation.py` | system Python 3.10+ | Batch runner. Reads the JSON configuration, archives a timestamped copy of it, then starts one headless Blender process (`blender -b`) per seed listed under `simulation_run.seeds`. Seeds are processed one after another; the runner itself does not parallelise. |
| `stripGen_Ana_automate.py` | Blender's Python | Thin entry point. Parses `--seed` and `--config` after the `--` separator, builds a `SimulationConfig` and calls `run_full_pipeline()`. Without `--seed` the seed defaults to 42. |
| `simulation/` | Blender's Python | The pipeline itself, assembled from mixins in `simulation/pipeline.py` (`StripDroppingSimulation`). |
| `config.json` | | All run parameters. Template and key descriptions: [`config.example.json`](../config.example.json). |
| `StripsGen_outLetSimulation_init.blend` | | Base scene. Holds the camera, lighting, render engine and render resolution; the scripts do not set these. |
| `generate_configs.py`, `generate_batch_scripts.py` | system Python | Parameter sweep and SLURM job generation, see [reproducibility.md](reproducibility.md#parameter-sweeps-and-cluster-runs). |

Inside `simulation/`:

| Module | Responsibility |
|---|---|
| `config.py` | `SimulationConfig` (reads the JSON sections, applies defaults) and `StripData` (pre-generated per-strip values) |
| `scene.py` | Scene clearing, belt, spawn-zone indicator, strip objects and their rigid-body settings |
| `physics.py` | Seeded pre-generation of strip data, collision-avoiding spawn schedule |
| `density.py` | Volumetric (3D) and projected (2D) density in the measurement box |
| `polarization.py` | Per-strip polarization shader node group and strip-angle updates |
| `annotation.py` | Oriented-box labels per measurement frame |
| `rendering.py` | Camera alignment, four analyzer renders, AoLP image, database write |
| `database.py` | `DatabaseManager`, the SQLite `results` table |

## Call chain

```
python run_simulation.py config.json
  -> copy config.json to <db_output_path>/config_<YYYYmmdd_HHMMSS>.json
  -> for each seed:
       blender -b StripsGen_outLetSimulation_init.blend -P stripGen_Ana_automate.py -- --seed <seed> --config <config>
         -> StripDroppingSimulation.run_setup()          (setup phase)
         -> bpy.ops.ptcache.bake_all(bake=True)         (physics bake)
         -> StripDroppingSimulation.run_analysis_and_save()  (analysis phase)
```

Blender can also be started directly with the command above. In that case no copy of the
configuration is archived, because the archiving happens in `run_simulation.py`.

## Setup phase

`run_setup()` in `simulation/pipeline.py`:

1. **Clear the scene** (`scene.py`, `clear_scene`). Deletes all mesh objects, frees the
   rigid-body cache, unlinks all objects from the rigid-body world and removes unused
   materials. Camera and lights from the `.blend` file are kept.
2. **Pre-generate strip data** (`physics.py`, `pre_generate_strip_data`). Seeds Python's
   `random` module with the run seed and draws, for each strip in order: width, length,
   height (uniform within the `fixed_parameters` ranges), the spawn position along the
   outlet width (`outlet_y_range`), and three rotation angles (see below). The planned
   spawn frame of strip *i* (0-based) is `1 + i * spawn_interval`.
3. **Compute the spawn schedule** (`physics.py`, `calculate_spawn_schedule`), see below.
4. **Create the spawn-zone indicator**, a wireframe box that is hidden in renders.
5. **Create the belt** (`scene.py`, `_create_animated_belt`), a plane with a passive,
   kinematic rigid body that is moved along x by linear keyframes at `belt_speed` length
   units per frame.
6. **Create all strips** (`scene.py`, `create_all_strips_with_smart_spawning`). Every
   strip exists from frame 1 on. Until its scheduled spawn frame it is parked, kinematic,
   at a storage position slightly offset from the outlet; at the spawn frame it is moved
   to the outlet and switched to a dynamic rigid body, so it starts with zero velocity.

### Initial orientation

`physics.py:28-33` sets the Euler angles (radians) as

| Axis | Value |
|---|---|
| x (tilt) | uniform in [-`max_tilt_degrees`, +`max_tilt_degrees`] |
| y (tilt) | 10 degrees plus uniform in [-`max_tilt_degrees`, +`max_tilt_degrees`] |
| z (in-plane spin) | uniform in [0, 2 pi) |

With the default `max_tilt_degrees = 10` the y tilt lies in [0, 20] degrees. The
in-plane orientation is drawn over the full circle, so the deposited strip orientations
are not restricted to a narrow band around the belt direction. The key
`max_rotation_degrees` is read into `SimulationConfig` but not used by the current code.

> **Note.** The paper describes yaw in [-5, 5] degrees, pitch and roll in [-10, 10]
> degrees. The code above is what runs.

### Spawn schedule

Strips are scheduled in index order. For a strip with planned frame *f*, the code checks
every strip already scheduled in frames *f*-10 to *f*. A conflict exists when both

- the distance between the two spawn positions is smaller than
  `|h_a| + |h_b| + spawn_clearance_radius`, where `|h|` is the length of a strip's
  half-extent vector (half its space diagonal), and
- the earlier strip has fallen less than 2.0 length units, estimated as
  `0.5 * 9.81 * (frames_since_spawn / 24)^2`.

On a conflict the strip is delayed by one frame and checked again, at most 50 frames
past its planned frame. Spawn positions share the same x and z
(`outlet_x_pos`, `outlet_z_pos + spawn_height_offset`), so in practice the distance is
the difference in y.

> **Note.** The paper describes the safe distance as the maximum of the half-extents plus
> a fall-distance estimate plus the clearance. In the code the fall distance is a
> separate condition, not a term of the sum, and the half-extents enter as diagonal
> lengths.

## Physics bake

`bpy.ops.ptcache.bake_all(bake=True)` runs Blender's rigid-body solver (Bullet) over
frames 1 to `simulation_frames`. The solver settings (substeps, iterations) are those
stored in the `.blend` file.

### Hard-coded physical parameters

These values are set in code, not in `config.json`. Change them in the file named.

| Parameter | Value | Location |
|---|---|---|
| Strip mass | 0.1 (fixed, not derived from volume) | `simulation/scene.py:149` |
| Strip linear damping | 0.6 | `simulation/scene.py:150` |
| Strip angular damping | 0.8 | `simulation/scene.py:151` |
| Strip friction | 0.3 | `simulation/scene.py:154` |
| Strip restitution | 0.1 | `simulation/scene.py:155` |
| Strip collision shape, margin | box, 0.001 | `simulation/scene.py:148,152` |
| Strip deactivation | off | `simulation/scene.py:153` |
| Belt friction | 0.9 | `simulation/scene.py:71` |
| Belt collision shape, margin | box, 0.001 | `simulation/scene.py:68-69` |
| Strip base colour, degree of polarization | (0.8, 0.6, 0.4), 1.0 | `simulation/scene.py:127-128` |

Gravity, the rigid-body time step, lighting and the render engine come from the `.blend`
file.

> **Note.** The paper says strip mass is computed from geometry and a material density.
> The code sets a constant mass.

## Analysis phase

`run_analysis_and_save()` in `simulation/rendering.py` visits each frame in
`density_calculation.measurement_frames` in the listed order and, per frame:

1. writes the oriented-box labels ([annotations.md](annotations.md#oriented-box-labels)),
2. computes the 3D and 2D density (below),
3. aligns the camera, renders the four analyzer images and computes the AoLP image
   (below),
4. inserts one row into the SQLite database
   ([reproducibility.md](reproducibility.md#sqlite-database)).

An error in one frame is logged and the loop continues with the next frame.

### Measurement box

The measurement box is an axis-aligned box given by `measurement_box_center` and
`measurement_box_dims`. Density, labels and the camera framing all refer to it.

### Volumetric density

`density.py`, `calculate_subsection_density`:

- A strip is a candidate if its world-space axis-aligned bounding box overlaps the
  measurement box in x, y and z.
- For each candidate, an exact Boolean intersection with the box is evaluated and the
  volume of the intersected part is added to `V_strips`. Strips are therefore clipped at
  the box boundary.
- `density_3d = V_strips / V_box`. `strips_inside_box_count` is the number of candidates
  whose intersected volume exceeds 1e-9.

> **Note.** The paper describes membership by "at least one of eight corners inside the
> box" and adding the full strip volume. The code uses bounding-box overlap and the
> clipped volume, so it does not overestimate at the boundary.

`strips_inside_box_count` is the count that `methods_comparison/` uses as the ground-truth
strip count of a frame (`methods_comparison/_constants.py`, `EXP09_COL_GT_COUNT`).

### Projected density

`density.py`, `calculate_subsection_density2D`:

- Candidates are selected with the same bounding-box overlap test.
- All candidate meshes are merged and flattened to z = 0, and a BVH tree is built.
- A regular grid of 1000 x 1000 sample points over the box footprint is ray-cast from
  below. `density_2d` is the fraction of points that hit a strip.

Overlapping strips are counted once, so `density_2d` is a coverage fraction.

### Camera and polarization rendering

`align_camera_to_box()` switches the scene camera to orthographic, places it at the box
centre at z = 20 looking straight down, and sets the orthographic scale to the larger of
the box's x and y dimension.

Each strip carries its own material with the node group `PolarizationShader_PerStrip`
(`polarization.py`). Its emission colour is

```
BaseColor * Degree * cos^2(StripAngle - AnalyzerAngle)
```

`StripAngle` is the strip's long axis projected into the camera plane, updated for every
strip before each render. For each analyzer angle in 0, 45, 90 and 135 degrees the
`AnalyzerAngle` input of every material is set and one still is rendered to PNG.

### AoLP image

The four renders are read back with Blender's image API. Each is converted to luminance
with Rec. 709 weights (`0.2126 R + 0.7152 G + 0.0722 B`, `rendering.py:138-140`), and
the AoLP is computed per pixel as

```
AoLP = 0.5 * atan2(I45 - I135, I0 - I90 + 1e-9)          (rendering.py:145-148)
```

Using the two-argument `atan2` resolves the quadrant, so the result covers
(-pi/2, +pi/2] without the ambiguity of a single-argument arctangent. For storage the
value is mapped linearly to [0, 1],

```
AoLP_norm = clip((AoLP + pi/2) / pi, 0, 1)                (rendering.py:150-151)
```

written as a grey value into the R, G and B channels of a float image, and saved as PNG
by Blender. The quantisation to the PNG's integer range and any colour-space handling
are done by Blender's image writer with the settings of the scene; the code applies no
explicit floor or rounding.

> **Note.** The paper states a single-argument arctan with epsilon 1e-6 and an explicit
> floor to [0, 255]. The code uses `atan2` with epsilon 1e-9 and leaves the 8-bit
> conversion to Blender.

Only the AoLP is computed. DoLP and intensity images are not written; the four analyzer
images are kept, so both can be derived from them afterwards.
