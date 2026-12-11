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

6 test-split CTs × 2 organs, mean ± SD over the 6 cases. Full tables: [results/results.md](results/results.md).

**Sanity checks.** Spearman rank correlation of each map with the trained-model map (1 = unchanged, 0 = no rank relation, negative = inverted ranking).

| method | liver: all layers randomised | liver: other class | pancreas: all layers randomised | pancreas: other class |
|---|---|---|---|---|
| Grad-CAM, decoder | 0.11 ± 0.16 | −0.67 ± 0.04 | 0.04 ± 0.10 | 0.25 ± 0.46 |
| Grad-CAM, bottleneck | 0.09 ± 0.11 | 0.14 ± 0.43 | 0.07 ± 0.12 | 0.08 ± 0.26 |
| Integrated Gradients | 0.65 ± 0.05 | 0.73 ± 0.03 | 0.68 ± 0.04 | 0.74 ± 0.03 |
| *IG's input term \|x − baseline\| alone* | *0.66 ± 0.05* | | *0.62 ± 0.05* | |

**Faithfulness.** Mean predicted organ probability while the top-ranked voxels are removed (deletion, lower
is better) or restored (insertion, higher is better); in brackets, the cases in which the method beats all
5 random orders.

| method | liver deletion ↓ | liver insertion ↑ | pancreas deletion ↓ | pancreas insertion ↑ |
|---|---|---|---|---|
| Grad-CAM, decoder | 0.98 ± 0.00 (0/6) | 0.00 ± 0.00 (0/6) | 0.85 ± 0.09 (3/6) | 0.05 ± 0.08 (0/6) |
| Grad-CAM, bottleneck | 0.82 ± 0.10 (6/6) | 0.16 ± 0.09 (0/6) | 0.87 ± 0.09 (2/6) | 0.07 ± 0.06 (0/6) |
| Integrated Gradients | 0.92 ± 0.03 (6/6) | 0.48 ± 0.07 (5/6) | 0.70 ± 0.17 (6/6) | 0.52 ± 0.09 (6/6) |
| Occlusion | 0.48 ± 0.03 (6/6) | 0.41 ± 0.01 (4/6) | 0.22 ± 0.05 (6/6) | 0.33 ± 0.06 (4/6) |
| random order | 0.97 ± 0.01 | 0.33 ± 0.08 | 0.90 ± 0.04 | 0.21 ± 0.09 |

**Context and robustness.** Dice vs reference on the patch.

| input | liver | pancreas |
|---|---|---|
| unchanged | 0.98 ± 0.01 | 0.90 ± 0.04 |
| only the organ kept (0 mm context) | 0.00 ± 0.00 | 0.00 ± 0.00 |
| organ + 15 mm kept | 0.96 ± 0.03 | 0.00 ± 0.00 |
| organ + 30 mm kept | 0.98 ± 0.02 | 0.45 ± 0.38 |
| organ + 60 mm kept | 0.98 ± 0.01 | 0.86 ± 0.06 |
| all other predicted structures removed | 0.97 ± 0.01 | 0.80 ± 0.06 |
| noise σ = 100 / 200 HU | 0.96 / 0.95 | 0.81 / 0.70 |
| intensity shift ±100 HU (removed by instance normalisation) | 0.98 | 0.90 |
| resolution 2× / 3× lower | 0.97 / 0.94 | 0.86 / 0.75 |

Also measured: Integrated Gradients completeness error 0.14 ± 0.11 (liver) and 0.14 ± 0.10 (pancreas);
target score at 1% of the input intensity / at full intensity 1.000 ± 0.001 and 1.002 ± 0.003.

## Setup

- Model: TotalSegmentator 2.18.0, `total` task, `--fast` network (task 297: 3 mm, nnU-Net v2
  `PlainConvUNet`, 16.6 M parameters, fold 0), weights Apache-2.0. Runs on an NVIDIA RTX 5060 Ti (PyTorch 2.15, CUDA 13.2); also runs on CPU.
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
within 0.5% of the target at full intensity (see Results). Along the usual path from an all-zero
baseline the gradients therefore vanish, and the attributions sum to about 0 instead of
F(x) − F(0) (completeness error ≈ 1.0 on case s0013 pancreas, in a pilot run that is not part of the saved results). A blurred baseline avoids this.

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

- **Passing the randomisation test does not make a map faithful.** Both Grad-CAM variants lose their
  ranking when all weights are randomised (Spearman 0.04–0.11), as a model-dependent explanation should.
  But restoring voxels in Grad-CAM order brings the organ back worse than random order in every case
  (insertion 0/6 in all four Grad-CAM rows). Deletion is mixed: bottleneck Grad-CAM beats random for the
  liver in 6/6 cases, the others in 0–3 of 6. Decoder Grad-CAM is positive in 99% of the patch, and none of
  its top 1% voxels lie inside the organ or within 15 mm of it (results/results.md).
- **Partial randomisation and another target can invert a map.** With only the output layer randomised,
  or with another class as target, decoder Grad-CAM for the liver correlates about −0.66 with the original:
  the ranking flips rather than vanishing. For the pancreas these values vary widely between cases
  (other class 0.25 ± 0.46).
- **Integrated Gradients beats random order in most cases but mostly fails the randomisation test.** It
  beats all random orders in 12/12 deletion and 11/12 insertion curves (with a small margin for liver
  deletion: 0.92 vs 0.97), but after all weights are randomised its maps still correlate 0.65–0.68 with the
  trained-model maps, about as much as the input term |x − baseline| alone does (0.62–0.66). Much of an IG
  map's ranking is image structure, not model behaviour. Explaining another class over the same mask
  barely changes it either (0.73–0.74).
- **Occlusion** gives the strongest deletion drop, but it uses the same perturbation (mean-value fill)
  as the deletion test, so this agreement is partly by construction. Its maps are coarse (48 mm).
- **Context.** For these cases the model needs surrounding anatomy: with only the organ visible it
  segments nothing in either organ. The liver needs about 15 mm of context; the pancreas needs about
  60 mm, and removing the other predicted structures lowers pancreas Dice from 0.90 to 0.80. Masked
  inputs are far from the training distribution, so this shows dependence on context, not which context
  the model uses.
- **Robustness.** Noise and lower resolution reduce pancreas Dice much more than liver Dice. Global
  intensity shifts of ±100 HU have no effect, but that is expected from the architecture, not a robustness
  result: a constant added to the (already clipped and normalised) input is removed by instance
  normalisation after the first convolution, apart from border effects. The same property makes the
  network almost scale-invariant.
- **Not shown:** anything about other organs, other TotalSegmentator models (1.5 mm, v3), other scanners,
  or clinical usefulness. 6 cases give a direction, not a population estimate.
- **CPU vs GPU.** The runs used an RTX 5060 Ti (CUDA 13.2, deterministic cuDNN settings). On case s0013
  liver, recomputing on the CPU gave Grad-CAM maps with Spearman ≥ 0.99997 and Integrated Gradients with
  Spearman 0.985 against the GPU maps (completeness error 0.107 on the GPU, 0.122 on the CPU), and context Dice
  equal to 4 decimals ([results/cpu_vs_gpu.json](results/cpu_vs_gpu.json)). On the GPU, repeated runs in one
  process are bit-identical; across processes IG differed by at most 0.3% (Spearman 0.99998). The randomly
  initialised weights in the cascade differ between CPU and GPU, so those maps are only comparable in
  distribution.

## Limits

- 6 cases, one model (`--fast`, 3 mm), one organ-centred patch per organ. The numbers describe these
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
uv sync                                         # Python 3.12; CUDA PyTorch on Windows, CPU on Linux (uv.lock)
uv run python scripts/fetch_cases.py --n 6      # ~150 MB via HTTP range reads into data/
uv run python scripts/check_pipeline.py data/s0013
uv run python scripts/run_case.py data/s0013 data/s0029 data/s0038 data/s0040 data/s0119 data/s0235  # ~40 min on an RTX 5060 Ti, ~5 h on CPU
uv run python scripts/aggregate.py              # results/summary.json, results/results.md
PYTHONPATH=scripts uv run python scripts/compare_devices.py runs/s0013_liver  # CPU vs GPU
uv run python scripts/render_viewer.py          # site/data.json, site/img/
uv run pytest
```

Model weights (135 MB) download on first use into `weights/` (`TOTALSEG_HOME_DIR`). Data, weights and
per-case maps are not committed.

## Licence

Code: MIT. TotalSegmentator: Apache-2.0. Images in `site/img` are derived from the TotalSegmentator
dataset v2.0.1, Wasserthal et al., Radiology: AI 2023, CC BY 4.0.
