# Documentation

These pages describe how the pipeline in this repository is organised, which files it
writes, and how the training datasets are assembled from them. They accompany the paper

> P. Flore, F. Roeder, K. Chen, A. Gebhard. *A Process-Informed, Photorealistic Digital
> Twin for Vision-Based Inline Inspection of C-SMC Strip Deposition.*
> Composites Part A: Applied Science and Manufacturing, under review.
> Preprint: [arXiv:2610.28050](https://arxiv.org/abs/2610.28050) (v1, third review round;
> the revised version with Appendices A and B follows after acceptance)

and take the place of the software, file-format and dataset details that were moved out
of the paper's methods section. The paper's Appendix A keeps the details needed to judge
the method and points here for the rest.

Every statement here describes the code on the `main` branch. Where the paper's prose and
the code differ, these pages follow the code and say so in a "Note" paragraph.

| Page | Content |
|---|---|
| [pipeline.md](pipeline.md) | Components, call chain, setup and analysis phases, spawn scheduling, density metrics, polarization rendering and AoLP, hard-coded physics parameters |
| [annotations.md](annotations.md) | Output files per measurement frame, file naming, oriented-box label format and its conversion to the Ultralytics OBB format, point CSV files, Gaussian density maps and their self-consistency check (paper Fig. 1D) |
| [datasets.md](datasets.md) | How rendered frames become YOLO, YOLO-OBB and CSRNet datasets: splits (frame-level and run-disjoint), directory layout, `data.yaml` |
| [compute.md](compute.md) | Hardware, software and wall-clock cost of the paper's sweep, recounted from the run databases |
| [reproducibility.md](reproducibility.md) | Seeding, what is and is not deterministic, configuration archive, SQLite schema, parameter sweeps on a cluster, FAIR mapping |

A small example dataset with oriented-box, point and density-map labels lies in
[`examples/sample_dataset/`](../examples/sample_dataset/README.md): eight synthetic
frames from three runs, enough to run the dataset builders and to regenerate the
paper's Fig. 1.

Installation, configuration and the first run are covered in the top-level
[README](../README.md#quickstart); the configuration keys are commented in
[`config.example.json`](../config.example.json).

## Dataset sizes and runtime

The size of the generated corpus is reported in the paper (Results). The hardware, the
wall-clock cost per measurement frame and per run, and how it was measured are in
[compute.md](compute.md); the paper no longer carries them. The full corpus is not part
of this repository; the paper's Code and Data Availability statement says how to obtain
it.
