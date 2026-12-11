# Do explanations of TotalSegmentator explain the model?

Saliency maps for medical segmentation can look convincing while being nearly independent of the
model ([Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)). This project audits explanations of
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (an nnU-Net CT segmentation model)
instead of only showing heatmaps:

1. **Attributions** for one organ: Seg-Grad-CAM, Integrated Gradients, occlusion.
2. **Sanity checks**: do the maps change when the weights are randomised, layer by layer?
3. **Faithfulness**: deletion and insertion curves against a random ordering.
4. **What the model relies on**: masking context outside the organ, noise, intensity and resolution changes, measured as Dice change.

> Work in progress. Not for clinical use.

## Scope

- Model: TotalSegmentator 2.18.0, `total` task, `--fast` network (3 mm, nnU-Net v2, task 297), CPU.
- The network is explained on **one organ-centred patch** (112×112×128 voxels = 336×336×384 mm),
  not the full TotalSegmentator pipeline with sliding window and post-processing.
- Data: a few held-out test cases of the TotalSegmentator dataset (CC BY 4.0), see [docs/DATA.md](docs/DATA.md).
- Related work and what this adds: [docs/RELATED.md](docs/RELATED.md).

## Setup

```bash
uv sync                                   # Python 3.12, CPU PyTorch, pinned in uv.lock
uv run python scripts/fetch_cases.py --n 6  # ~10-40 MB per case via range reads, into data/
uv run python scripts/check_pipeline.py data/s0013
uv run pytest
```

Model weights (135 MB) download on first use into `weights/` (`TOTALSEG_HOME_DIR`).

## Pipeline check

`scripts/check_pipeline.py` verifies that the single-patch forward pass used for all attributions
reproduces nnU-Net's own sliding-window prediction. Case s0013, Dice on the 3 mm grid:

| organ | single patch vs sliding window | single patch vs reference | sliding window vs reference |
|---|---|---|---|
| liver | 0.995 | 0.988 | 0.988 |
| pancreas | 0.981 | 0.945 | 0.943 |
| kidney right | 0.993 | 0.978 | 0.978 |
| kidney left | 0.993 | 0.954 | 0.955 |

## Licence

Code: MIT. TotalSegmentator: Apache-2.0. Data: CC BY 4.0 (Wasserthal et al. 2023).
