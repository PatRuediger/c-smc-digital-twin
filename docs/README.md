# Documentation

These pages describe how the pipeline in this repository is organised, which files it
writes, and how the training datasets are assembled from them. They accompany the paper

> P. Flore, F. Roeder, K. Chen, A. Gebhard. *A Process-Informed, Photorealistic Synthetic
> Data Generator for Vision-Based Inline Inspection of C-SMC Strip Deposition.*
> Composites Part A: Applied Science and Manufacturing, under review.
> Preprint: [arXiv:2610.28050](https://arxiv.org/abs/2610.28050)

and take the place of the software, file-format and dataset details that were moved out
of the paper's methods section. The paper refers to this material as Appendix A.

Every statement here describes the code on the `main` branch. Where the paper's prose and
the code differ, these pages follow the code and say so in a "Note" paragraph.

| Page | Content |
|---|---|
| [pipeline.md](pipeline.md) | Components, call chain, setup and analysis phases, spawn scheduling, density metrics, polarization rendering and AoLP, hard-coded physics parameters |
| [annotations.md](annotations.md) | Output files per measurement frame, file naming, oriented-box label format, point CSV files, Gaussian density maps |
| [datasets.md](datasets.md) | How rendered frames become YOLO and CSRNet datasets: splits, directory layout, `data.yaml` |
| [reproducibility.md](reproducibility.md) | Seeding, what is and is not deterministic, configuration archive, SQLite schema, parameter sweeps on a cluster, FAIR mapping |

Installation, configuration and the first run are covered in the top-level
[README](../README.md#quickstart); the configuration keys are commented in
[`config.example.json`](../config.example.json).

## Dataset sizes and runtime

The size of the generated corpus and the wall-clock cost per measurement frame are
reported in the paper (Section "Computational Cost", Table "Wall-clock cost of the
generation analysis phase"). They are not repeated here. The full corpus is not part of
this repository; the paper's Code and Data Availability statement says how to obtain it.
