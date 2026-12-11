# Do explanations of TotalSegmentator explain the model?

Saliency maps for medical segmentation can look convincing while being nearly independent of the
model ([Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)). This project tests explanations of
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (an nnU-Net CT segmentation model)
for liver and pancreas instead of only showing heatmaps:

1. **Sanity checks**: do the maps change when the weights are randomised, layer by layer, or when another class is explained?
2. **Faithfulness**: does removing the voxels a map ranks highest hurt the prediction more than removing random voxels?
3. **What the model relies on**: Dice when context around the organ is removed, or under noise, intensity and resolution changes.

**Viewer:** `site/` (GitHub Pages) shows a CT slice, masks and every map side by side for each case, plus all numbers.
Not for clinical use.

## Results

RESULTS_PLACEHOLDER

## Setup

- Model: TotalSegmentator 2.18.0, `total` task, `--fast` network (task 297: 3 mm, nnU-Net v2
  `PlainConvUNet`, 16.6 M parameters, fold 0), weights Apache-2.0. CPU only (PyTorch 2.15 CPU, 6 threads).
- Data: 6 abdominal CTs from the public **test split** of the TotalSegmentator dataset v2.0.1
  (CC BY 4.0): s0013, s0029, s0038, s0040, s0119, s0235. See [docs/DATA.md](docs/DATA.md).
- Input: the CT is reoriented and resampled to 3 mm exactly as TotalSegmentator does, normalised by
  nnU-Net's own preprocessor, and one **112×112×128 patch** (336×336×384 mm) is cut, centred on the
  reference organ. The network is explained on this patch, not on the full sliding-window pipeline.
  `scripts/check_pipeline.py` checks that the patch prediction matches nnU-Net's sliding-window
  prediction (case s0013: Dice 0.98–0.995 per organ).
- Target: the **sum of the organ's raw logits over its predicted mask** in the patch. Attribution
  magnitudes therefore grow with organ size; maps are compared by rank.
- Seeds: everything is seeded with 0 (`SEED` in `scripts/run_case.py`).

## Methods

| method | details |
|---|---|
| Seg-Grad-CAM, decoder | [Vinogradova et al. 2020](https://arxiv.org/abs/2002.11434) on `decoder.stages.1` (1/4 resolution), ReLU, trilinear upsampling |
| Seg-Grad-CAM, bottleneck | same on `encoder.stages.4` (1/16 resolution) |
| Integrated Gradients | Captum, 32 steps, **blurred-image baseline** (Gaussian σ = 15 mm), see below |
| Occlusion | non-overlapping 48 mm cubes inside the organ's bounding box (+24 mm), filled with the dataset mean; drop of the target per voxel |

**Why not a zero baseline for Integrated Gradients.** nnU-Net normalises every layer per instance, so
the network is almost invariant to scaling the input: the target at 1% of the input intensity is
within 0.1% of the target at full intensity (table above). Along the usual path from an all-zero
baseline the gradients therefore vanish, and the attributions sum to about 0 instead of
F(x) − F(0) (completeness error ≈ 1.0 on case s0013). A blurred baseline avoids this.

**Sanity checks.** Cascading randomisation re-initialises layers (their default initialisation,
seeded) cumulatively from the output layer to the first encoder stage, in 10 steps. Each map is
compared with the trained-model map by Spearman rank correlation of absolute values and by SSIM
(each map clipped at its 99.5th percentile). Target randomisation explains a randomly chosen other
class over the same mask. Label randomisation in the sense of Adebayo et al. needs retraining and
was not done. Integrated Gradients uses 8 steps in the sanity checks.

**Faithfulness.** Voxels are removed (deletion) or restored into an all-mean image (insertion) in the
order a map ranks them, highest first, ties at random. Steps: 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50 % of
the patch. The score is the predicted organ probability averaged over the original predicted mask;
the table reports its mean over these steps (an area on a log-fraction axis). Each map is compared with
5 random orders; "better than all random orders" counts cases where the method beats every one of them.

**Context and robustness.** Everything farther than 0/15/30/60 mm from the predicted organ is set to the
mean; all other predicted structures are set to the mean; Gaussian noise (25–200 HU); intensity shift
(±50, ±100 HU); resolution lowered 2× and 3× and resampled back. Dice against the reference mask.

## What the results do and do not show

RESULTS_DISCUSSION_PLACEHOLDER

## Limits

- 6 cases, one model (`--fast`, 3 mm), one organ-centred patch per organ, CPU. The numbers describe these
  cases; they are not estimates for TotalSegmentator in general.
- All cases come from Siemens scanners. The test split is very likely, but not confirmed by the authors,
  held out of the released weights ([docs/DATA.md](docs/DATA.md)).
- Removed voxels are set to the dataset mean (about −50 HU), also used for padding where the patch
  extends past the scan. Perturbed inputs are not re-clipped. Other fill values can change the curves.
- Integrated Gradients is only approximately complete (error reported above); occlusion is coarse (48 mm);
  the viewer shows positive attributions only.
- Faithfulness is measured by removing voxels, which creates inputs the model never saw
  ([Hooker et al. 2019](https://arxiv.org/abs/1806.10758)).
- Related work and what is new here: [docs/RELATED.md](docs/RELATED.md).

## Reproduce

```bash
uv sync                                         # Python 3.12, CPU PyTorch, pinned in uv.lock
uv run python scripts/fetch_cases.py --n 6      # ~150 MB via HTTP range reads into data/
uv run python scripts/check_pipeline.py data/s0013
uv run python scripts/run_case.py data/s0013 data/s0029 data/s0038 data/s0040 data/s0119 data/s0235  # ~5 h CPU
uv run python scripts/aggregate.py              # results/summary.json, results/results.md
uv run python scripts/render_viewer.py          # site/data.json, site/img/
uv run pytest
```

Model weights (135 MB) download on first use into `weights/` (`TOTALSEG_HOME_DIR`). Data, weights and
per-case maps are not committed.

## Licence

Code: MIT. TotalSegmentator: Apache-2.0. Images in `site/img` are derived from the TotalSegmentator
dataset v2.0.1, Wasserthal et al., Radiology: AI 2023, CC BY 4.0.
