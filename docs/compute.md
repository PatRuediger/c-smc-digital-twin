# Computing cost of the paper's sweep

This page replaces the section "Computational Cost" and its runtime table, which were
moved out of the paper in the fourth revision round.

## Hardware and software

The paper's dataset (5 strip counts x 4 belt speeds, five seeds each, see
[reproducibility.md](reproducibility.md#parameter-sweeps-and-cluster-runs)) was
generated on the high-performance compute cluster of RPTU Kaiserslautern-Landau. Each
configuration ran as one job on a single node with 8 CPU cores, 48 GB of RAM and one
NVIDIA V100 GPU, using Blender 4.0 with the Cycles renderer at a resolution of
512 x 512 px. The job template in `generate_batch_scripts.py` requests the same node
shape (`-N 1`, `-n 8`, `--mem=48G`, `--gres=gpu:1`).

> **Note.** The paper's dataset was generated on the cluster with Blender 4.0 and Cycles.
> The committed base scene `StripsGen_outLetSimulation_init.blend` was later saved with
> Blender 4.4 and stores `BLENDER_EEVEE_NEXT` as its render engine. To reproduce the
> paper's setup, set `Render Properties > Render Engine` to Cycles before comparing run
> times.

## What is timed

The database stores an insert time stamp (`timestamp`, one-second resolution) for each
measurement frame ([reproducibility.md](reproducibility.md#sqlite-database)). The time
between two consecutive rows of a run is the cost of one measurement frame in the
analysis phase ([pipeline.md](pipeline.md#analysis-phase)): writing the labels,
computing the two densities, rendering the four analyzer images, computing the AoLP and
writing the row. The one-time scene setup and the rigid-body bake run before the first
measurement frame and are not included; they add a smaller, density-dependent overhead
per run.

## Run times

Recounted on 2026-12-14 from the `stripGen_results.db` files of the 100 runs of the
sweep (20 runs per strip count, 33 measurement frames each):

| Strips per run | Time per measurement frame (median) | Time per run, 33 frames (median, range over 20 runs) |
|---|---|---|
| 1000 | 11 s | 6.2 min (5.0 to 6.6) |
| 1250 | 11 s | 6.1 min (5.9 to 9.6) |
| 1500 | 14 s | 7.7 min (7.0 to 8.0) |
| 1750 | 27 s | 14.7 min (9.0 to 18.3) |
| 2000 | 26 s | 14.1 min (10.2 to 20.6) |

The time per run is the span from the first to the last measurement frame, scaled from
32 to 33 intervals. The cost grows with the number of strips in the scene, because every
strip's material is updated before each of the four renders and the density
computation intersects every candidate strip with the measurement box.

Because the seeded runs are independent, they can be distributed over any number of
nodes. `generate_batch_scripts.py` writes one job per configuration, so the five seeds
of a configuration run one after another inside that job and the configurations run in
parallel.

The per-frame medians match the table of earlier paper versions. Its per-run column
(6.0, 5.9, 7.5, 14.3 and 13.7 min) differs from the recount above by up to about one
minute; the recount is the reference.
