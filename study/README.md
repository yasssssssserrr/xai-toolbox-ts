# Do explanations of TotalSegmentator explain the model?

Saliency maps for medical segmentation can look convincing while being nearly independent of the
model ([Adebayo et al. 2018](https://arxiv.org/abs/1810.03292)). This project tests explanations of
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (an nnU-Net CT segmentation model)
for liver and pancreas instead of only showing heatmaps:

1. **Sanity checks**: do the maps change when the weights are randomised, layer by layer, or when another class is explained?
2. **Faithfulness**: does removing the voxels a map ranks highest hurt the prediction more than removing random voxels, or voxels ranked only by their distance to the organ?
3. **What the model relies on**: Dice when context around the organ is removed, or under noise, intensity and resolution changes.

**Viewer:** `site/` (static; open through a local web server) shows a CT slice, masks and every map side by side for each case, plus all numbers.
Not for clinical use.

## Results

6 test-split CTs × 2 organs, mean ± SD over the 6 cases. Full tables: [results/results.md](results/results.md).

**Headline: no tested method explains clearly more than where the organ is, although a few carry a small signal on top of location that depends on the trained weights.** The reference is a ranking
that only knows the organ's location: voxels sorted by distance to the predicted organ, nearest first. On
the pancreas nothing beats it on deletion or in ROAD; the best attribution map, LayerCAM at stage 0, ties
it in ROAD (gap 0.92 vs 0.93). Only mean-fill insertion favours some maps (Integrated Gradients 0.52,
LayerCAM 0.43–0.44, against 0.40), and ROAD does not confirm it (IG gap 0.10). On the liver only
Seg-Grad-CAM at the last decoder stage beats it, and only in ROAD (gap 0.81 vs 0.76, in 6/6 cases); at that
stage the map is the model's own logit map (see below), not an independent explanation.

**What was added after the first results.** The first version used Seg-Grad-CAM at decoder stage 1 and the
mean-value fill only, and concluded that Grad-CAM is no better than random. After review I added the other
decoder stages, HiResCAM, LayerCAM, Expected Gradients, ROAD-style removal and semantic occlusion. These
were chosen after seeing the first results, so the comparisons among them are exploratory.

**Location or explanation?** (added last, after all the results above.) A map can look faithful only
because the organ's surroundings matter. Two tests separate this, each fixed before it was run. (1) *Location-matched
null:* for every ranking, 5 orderings that keep its distance-to-organ profile (signed distance in 3 mm
shells, so each prefix has the same share of voxels from every shell) but are random inside each shell.
The ranking's ROAD gap minus the mean gap of its nulls is what the map adds beyond location. (2) *Randomised
weights:* the same test on the map of the fully randomised network, still scored by the trained network.
A ranking is called *learned weights* if it beats all 5 nulls in at least 5 of 6 cases with trained weights and in
at most 2 of 6 with randomised ones; *image or architecture structure* if it beats them in both;
*mostly location* if it beats them in fewer than 5 of 6 cases with trained weights.
Controls (random order, the signed-distance ranking itself) give 0.00 ± 0.00–0.02 in both organs.

| ranking | liver: above null (cases) | liver: randomised weights | liver reading | pancreas: above null (cases) | pancreas: randomised weights | pancreas reading |
|---|---|---|---|---|---|---|
| Seg-Grad-CAM, stage 3 | +0.13 (6/6) | −0.00 (1/6) | learned weights | +0.07 (4/6) | −0.00 (3/6) | mostly location |
| LayerCAM, stage 0 | +0.28 (6/6) | +0.15 (6/6) | image or architecture | +0.02 (4/6) | +0.01 (5/6) | mostly location |
| LayerCAM, stage 1 | +0.14 (6/6) | +0.10 (6/6) | image or architecture | −0.00 (2/6) | +0.01 (5/6) | mostly location |
| LayerCAM, stage 2 | +0.08 (6/6) | +0.05 (6/6) | image or architecture | +0.00 (4/6) | −0.04 (2/6) | mostly location |
| Integrated Gradients | +0.00 (3/6) | −0.02 (0/6) | mostly location | +0.10 (6/6) | −0.07 (0/6) | learned weights |
| Expected Gradients | +0.01 (6/6) | −0.01 (1/6) | learned weights (effect 0.01) | +0.28 (6/6) | −0.02 (1/6) | learned weights |
| Occlusion | +0.41 (6/6) | −0.43 (0/6) | learned weights | +0.23 (5/6) | −0.16 (0/6) | learned weights |

Values are the ROAD gap (LeRF − MoRF) minus the null mean, mean over 6 cases. HiResCAM at stage 2 and the
mean-fill deletion/insertion differences are in [results/results.md](results/results.md). Location share
(the share of the variance of the map's ranks that lies between distance shells) is 0.03–0.41 for the signed
maps, 0.00 for Integrated and Expected Gradients, and 1.00 for HiResCAM and LayerCAM at stage 3, which
therefore carry no information beyond the mask.

What this says. Occlusion and Expected Gradients (pancreas) add information beyond location, and it
disappears with the weights. Seg-Grad-CAM at stage 3 does so on the liver only. LayerCAM at stages 0–2
adds information on the liver, but 50–70% of it remains in a randomised network (image edges or
architecture, not learned weights), and on the pancreas it adds nothing. What it does not say: "above the
null" is not "good". Integrated and Expected Gradients rank voxels almost independently of distance, so
their null is close to a random order, and they sit far below the distance ranking in absolute ROAD gap
(IG 0.10, EG 0.38, distance 0.93 on the pancreas). Their extra information is real but small next to what
location gives.

**Mean-fill and ROAD, side by side.** Mean-fill: removed voxels are set to the dataset mean. ROAD: removed
voxels are replaced by noisy linear imputation; MoRF removes the most relevant voxels first (lower is
better), LeRF the least relevant first (higher is better), and the gap LeRF − MoRF summarises both.
Mean ± SD over 6 cases; the last column counts the cases whose ROAD gap exceeds the distance baseline's.

*Liver*

| ranking | mean-fill deletion ↓ | mean-fill insertion ↑ | ROAD MoRF ↓ | ROAD LeRF ↑ | ROAD gap ↑ | ROAD gap above distance baseline (cases) |
|---|---|---|---|---|---|---|
| Seg-Grad-CAM stage 3 | 0.44 ± 0.03 | 0.41 ± 0.02 | 0.17 ± 0.02 | 0.98 ± 0.00 | 0.81 ± 0.02 | 6/6 |
| HiResCAM stage 3 | 0.42 ± 0.03 | 0.24 ± 0.03 | 0.44 ± 0.15 | 0.99 ± 0.00 | 0.55 ± 0.15 | 0/6 |
| LayerCAM stage 3 | 0.43 ± 0.03 | 0.24 ± 0.03 | 0.42 ± 0.16 | 0.99 ± 0.00 | 0.56 ± 0.16 | 0/6 |
| LayerCAM stage 2 | 0.47 ± 0.07 | 0.41 ± 0.02 | 0.25 ± 0.05 | 0.98 ± 0.00 | 0.74 ± 0.05 | 0/6 |
| LayerCAM stage 1 | 0.51 ± 0.06 | 0.41 ± 0.03 | 0.26 ± 0.07 | 0.98 ± 0.00 | 0.72 ± 0.07 | 0/6 |
| LayerCAM stage 0 | 0.57 ± 0.07 | 0.41 ± 0.02 | 0.30 ± 0.09 | 0.98 ± 0.00 | 0.68 ± 0.08 | 1/6 |
| HiResCAM stage 2 | 0.44 ± 0.06 | 0.39 ± 0.04 | 0.30 ± 0.05 | 0.99 ± 0.00 | 0.68 ± 0.05 | 0/6 |
| Seg-Grad-CAM stage 1 (first draft) | 0.98 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 0.70 ± 0.08 | -0.28 ± 0.08 | 0/6 |
| Seg-Grad-CAM bottleneck | 0.82 ± 0.10 | 0.16 ± 0.09 | 0.74 ± 0.17 | 0.91 ± 0.09 | 0.18 ± 0.24 | 0/6 |
| Integrated Gradients | 0.92 ± 0.03 | 0.48 ± 0.07 | 0.96 ± 0.01 | 0.97 ± 0.01 | 0.01 ± 0.00 | 0/6 |
| Expected Gradients | 0.70 ± 0.24 | 0.46 ± 0.03 | 0.94 ± 0.02 | 0.97 ± 0.01 | 0.03 ± 0.02 | 0/6 |
| Occlusion (48 mm cubes) | 0.48 ± 0.03 | 0.41 ± 0.01 | 0.30 ± 0.04 | 0.98 ± 0.00 | 0.68 ± 0.04 | 0/6 |
| distance to organ | 0.48 ± 0.09 | 0.40 ± 0.03 | 0.22 ± 0.03 | 0.98 ± 0.00 | 0.76 ± 0.03 | – |
| random order | 0.97 | 0.33 | 0.98 ± 0.01 | – | – | – |

*Pancreas*

| ranking | mean-fill deletion ↓ | mean-fill insertion ↑ | ROAD MoRF ↓ | ROAD LeRF ↑ | ROAD gap ↑ | ROAD gap above distance baseline (cases) |
|---|---|---|---|---|---|---|
| Seg-Grad-CAM stage 3 | 0.02 ± 0.04 | 0.40 ± 0.04 | 0.10 ± 0.02 | 0.93 ± 0.02 | 0.83 ± 0.03 | 0/6 |
| HiResCAM stage 3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 0.34 ± 0.12 | 0.95 ± 0.01 | 0.61 ± 0.11 | 0/6 |
| LayerCAM stage 3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 0.34 ± 0.12 | 0.95 ± 0.02 | 0.61 ± 0.11 | 0/6 |
| LayerCAM stage 2 | 0.03 ± 0.05 | 0.43 ± 0.03 | 0.20 ± 0.09 | 0.94 ± 0.01 | 0.74 ± 0.09 | 0/6 |
| LayerCAM stage 1 | 0.04 ± 0.05 | 0.44 ± 0.03 | 0.12 ± 0.05 | 0.94 ± 0.01 | 0.82 ± 0.05 | 0/6 |
| LayerCAM stage 0 | 0.10 ± 0.03 | 0.43 ± 0.05 | 0.02 ± 0.01 | 0.94 ± 0.01 | 0.92 ± 0.01 | 3/6 |
| HiResCAM stage 2 | 0.03 ± 0.04 | 0.38 ± 0.04 | 0.36 ± 0.17 | 0.94 ± 0.01 | 0.59 ± 0.16 | 0/6 |
| Seg-Grad-CAM stage 1 (first draft) | 0.85 ± 0.09 | 0.05 ± 0.08 | 0.89 ± 0.07 | 0.75 ± 0.16 | -0.14 ± 0.23 | 0/6 |
| Seg-Grad-CAM bottleneck | 0.87 ± 0.09 | 0.07 ± 0.06 | 0.85 ± 0.13 | 0.86 ± 0.13 | 0.01 ± 0.21 | 0/6 |
| Integrated Gradients | 0.70 ± 0.17 | 0.52 ± 0.09 | 0.81 ± 0.09 | 0.91 ± 0.02 | 0.10 ± 0.07 | 0/6 |
| Expected Gradients | 0.22 ± 0.26 | 0.45 ± 0.04 | 0.57 ± 0.17 | 0.95 ± 0.00 | 0.38 ± 0.17 | 0/6 |
| Occlusion (48 mm cubes) | 0.22 ± 0.05 | 0.33 ± 0.06 | 0.12 ± 0.09 | 0.93 ± 0.02 | 0.81 ± 0.08 | 0/6 |
| distance to organ | 0.02 ± 0.04 | 0.40 ± 0.06 | 0.01 ± 0.01 | 0.94 ± 0.01 | 0.93 ± 0.01 | – |
| random order | 0.90 | 0.21 | 0.92 ± 0.02 | – | – | – |

**At the last decoder stage every CAM variant restates the logit map.** Stage 3 feeds a 1×1×1 output
layer, so the gradient of the target is that layer's weight inside the mask and 0 outside. HiResCAM and
LayerCAM there equal the masked logit map (Spearman 1.00 ± 0.00 in both organs, measured), and
Seg-Grad-CAM equals the logit map up to its bias (Spearman 0.90–0.98 with the logit map). LayerCAM at
stage 3 does not change when all weights are randomised (1.00 ± 0.00): the target mask is held fixed, and
the map is essentially that mask.

In the tables below, "Grad-CAM, decoder" is stage 1, the layer of the first draft, unless marked otherwise.

**Sanity checks.** Spearman rank correlation of each map with the trained-model map (1 = unchanged, 0 = no rank relation, negative = inverted ranking).

| method | liver: all layers randomised | liver: other class | pancreas: all layers randomised | pancreas: other class |
|---|---|---|---|---|
| Grad-CAM, decoder stage 1 | 0.11 ± 0.16 | −0.67 ± 0.04 | 0.04 ± 0.10 | 0.25 ± 0.46 |
| Grad-CAM, decoder stage 3 | −0.01 ± 0.01 | 0.36 ± 0.05 | −0.19 ± 0.04 | 0.41 ± 0.07 |
| HiResCAM, decoder stage 3 | 0.02 ± 0.01 | 0.84 ± 0.03 | 0.44 ± 0.09 | 0.90 ± 0.05 |
| LayerCAM, decoder stage 3 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| LayerCAM, decoder stage 2 | 0.32 ± 0.10 | 0.77 ± 0.06 | 0.14 ± 0.04 | 0.86 ± 0.03 |
| LayerCAM, decoder stage 0 | 0.52 ± 0.05 | 0.77 ± 0.08 | 0.48 ± 0.09 | 0.87 ± 0.03 |
| Grad-CAM, bottleneck | 0.09 ± 0.11 | 0.14 ± 0.43 | 0.07 ± 0.12 | 0.08 ± 0.26 |
| Integrated Gradients | 0.65 ± 0.05 | 0.73 ± 0.03 | 0.68 ± 0.04 | 0.74 ± 0.03 |
| Expected Gradients (real-CT baselines) | 0.36 ± 0.01 | 0.51 ± 0.02 | 0.37 ± 0.02 | 0.56 ± 0.02 |
| *IG's input term \|x − baseline\| alone* | *0.66 ± 0.05* | | *0.62 ± 0.05* | |
| *Expected Gradients' input term, mean \|x − baseline\|* | *0.30 ± 0.06* | | *0.21 ± 0.05* | |

**Faithfulness.** Mean predicted organ probability while the top-ranked voxels are removed (deletion, lower
is better) or restored (insertion, higher is better); in brackets, the cases in which the method beats all
5 random orders.

| method | liver deletion ↓ | liver insertion ↑ | pancreas deletion ↓ | pancreas insertion ↑ |
|---|---|---|---|---|
| Grad-CAM, decoder stage 1 | 0.98 ± 0.00 (0/6) | 0.00 ± 0.00 (0/6) | 0.85 ± 0.09 (3/6) | 0.05 ± 0.08 (0/6) |
| Grad-CAM, bottleneck | 0.82 ± 0.10 (6/6) | 0.16 ± 0.09 (0/6) | 0.87 ± 0.09 (2/6) | 0.07 ± 0.06 (0/6) |
| Integrated Gradients | 0.92 ± 0.03 (6/6) | 0.48 ± 0.07 (5/6) | 0.70 ± 0.17 (6/6) | 0.52 ± 0.09 (6/6) |
| Occlusion | 0.48 ± 0.03 (6/6) | 0.41 ± 0.01 (4/6) | 0.22 ± 0.05 (6/6) | 0.33 ± 0.06 (4/6) |
| distance to organ | 0.48 ± 0.09 (6/6) | 0.40 ± 0.03 (4/6) | 0.02 ± 0.04 (6/6) | 0.40 ± 0.06 (6/6) |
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
| Seg-Grad-CAM | [Vinogradova et al. 2020](https://arxiv.org/abs/2002.11434): channel weights = mean gradient of the target, ReLU (positive part), trilinear upsampling; on each of the 4 decoder stages (`scripts/gradcam_layers.py`) |
| HiResCAM, LayerCAM | [Draelos & Carin 2020](https://arxiv.org/abs/2011.08891): ReLU(Σ gradient ⊙ activation), no pooling of the gradient; LayerCAM (Jiang et al. 2021): positive gradients only. Same layers (`scripts/cam_variants.py`) |
| Seg-Grad-CAM, bottleneck | same on `encoder.stages.4` (1/16 resolution) |
| distance to organ | baseline: voxels ranked by Euclidean distance to the predicted mask, nearest first, ties at random (`scripts/distance_baseline.py`) |
| Integrated Gradients | Captum, 32 steps, **blurred-image baseline** (Gaussian σ = 15 mm), see below |
| Expected Gradients | [Erion et al. 2021](https://arxiv.org/abs/1906.10670): 32 samples, baselines = the organ-centred patches of the other 5 cases, so other patients' anatomy (`scripts/expected_gradients.py`) |
| Occlusion | non-overlapping 48 mm cubes inside the organ's bounding box (+24 mm), filled with the dataset mean; drop of the target per voxel |

**Which Grad-CAM layer.** The first draft used decoder stage 1 (1/4 resolution) as a compromise
between resolution and semantics, and concluded that Grad-CAM is no better than random. That was a
property of the layer: the conventional choice for segmentation is the last decoder stage before the
output layer (stage 3), which behaves very differently. All four decoder stages and the bottleneck are
reported, for three CAM variants. The main runs and the viewer still show Seg-Grad-CAM at stage 1; the
layer and variant comparisons reuse the saved patches, masks and random-order curves.

**ROAD-style removal.** Removed voxels are replaced by a harmonic interpolation of the kept voxels
(200 Jacobi iterations of the 6-neighbour mean, started from a smoothed estimate) plus Gaussian noise whose
standard deviation is that of the patch's own voxel-minus-neighbour-mean residual (about 0.13 in normalised
units, `scripts/road.py`, `src/xai_ts/impute.py`). Steps: 2, 5, 10, 20, 50 % of the patch, for MoRF and LeRF;
the score is the predicted organ probability over the original predicted mask, averaged over the steps.
The noise level was set once from the data, not tuned.

**Semantic occlusion.** Each predicted structure with at least 200 voxels within 60 mm of the organ is
removed by the same imputation, and the change of the organ's segmentation (1 − Dice against the
unperturbed prediction) is recorded next to a size-matched control: a compact blob of the same volume,
centred at random at least 45 mm from the organ (`scripts/semantic_occlusion.py`).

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

- **Beating random order is a weak test here.** The model needs context, so any ranking that puts the
  organ's surroundings first destroys the prediction quickly. Ranking voxels by distance to the organ
  alone beats every random order in 12/12 deletion curves.
- **Grad-CAM depends heavily on the layer, and no layer clearly adds something beyond location.**
  Seg-Grad-CAM at stage 3 passes the randomisation test (Spearman about 0 after all weights are
  randomised) and beats random order, but follows the model's own logit map (Spearman 0.90–0.98), so it
  largely restates the prediction. It ties the distance baseline on mean-fill and beats it on the liver
  in ROAD (0.81 vs 0.76). Stage 1, stage 2 (liver) and the bottleneck restore the organ worse than every
  random order in insertion (0/6); stage 1 is positive in 99% of the patch and none of its top 1% voxels
  lie within 15 mm of the organ. Passing the randomisation test did not imply faithfulness for any layer.
- **Separating location from explanation (null test above).** After removing what the organ's distance
  profile explains, the surviving signal is weight-dependent for occlusion (both organs), Expected Gradients
  and Integrated Gradients (pancreas) and Seg-Grad-CAM stage 3 (liver). It is not for LayerCAM, whose
  excess on the liver survives randomisation. The signal is a fraction of the location effect.
- **HiResCAM and LayerCAM do not fix this.** At stage 3 both are the masked logit map (Spearman 1.00), and
  LayerCAM there is unchanged by randomisation. At stages 0–2 LayerCAM is the best CAM: pancreas
  deletion 0.03–0.10 and insertion 0.43–0.44 (distance: 0.02 and 0.40), liver deletion 0.47–0.57 and
  insertion 0.41 (distance: 0.48 and 0.40), ROAD gap 0.92 / 0.82 / 0.74 on the pancreas (distance 0.93).
  But it keeps a high correlation after only the output layer is randomised (0.63–0.85) and a moderate one
  after all layers (0.14–0.53), so it depends only partly on the trained weights.
- **The two removal methods disagree for some maps.** Under ROAD, random removal barely hurts (organ
  probability 0.98 liver, 0.92 pancreas), because the imputation restores most of what was removed. Expected
  Gradients looks good on liver deletion with the mean fill (0.70) but its ROAD MoRF is 0.94, as for random:
  its deletion effect was an edge artefact of the fill, not evidence the model used. Stage-1 Seg-Grad-CAM
  has a negative ROAD gap: removing its least relevant voxels hurts more than removing its most relevant.
- **Expected Gradients with real-CT baselines** depends much less on the input term than Integrated
  Gradients (rank correlation with mean |x − baseline| 0.21–0.30 vs 0.62–0.66) and changes more under
  randomisation (0.36–0.37 vs 0.65–0.68), but it is noisy (two 8-sample runs correlate 0.45) and its ROAD
  gap is low (liver 0.03, pancreas 0.38). With 5 baselines from other patients, the baseline anatomy is
  misaligned with the target patch.
- **Partial randomisation and another target can invert a map.** With only the output layer randomised,
  or with another class as target, stage-1 Grad-CAM for the liver correlates about −0.66 with the original:
  the ranking flips rather than vanishing. For the pancreas these values vary widely between cases
  (other class 0.25 ± 0.46).
- **Integrated Gradients beats random order in most cases but mostly fails the randomisation test.** It
  beats all random orders in 12/12 deletion and 11/12 insertion curves (with a small margin for liver
  deletion: 0.92 vs 0.97), but after all weights are randomised its maps still correlate 0.65–0.68 with the
  trained-model maps, about as much as the input term |x − baseline| alone does (0.62–0.66). Much of an IG
  map's ranking is image structure, not model behaviour. Explaining another class over the same mask
  barely changes it either (0.73–0.74).
- **Against organ location** with the mean fill, Integrated Gradients is worse on deletion in every case
  (liver 0.92 vs 0.48, pancreas 0.70 vs 0.02) and better on insertion in 11/12 (0.48 vs 0.40, 0.52 vs 0.40);
  under ROAD its gap is 0.01 and 0.10 against 0.76 and 0.93. Occlusion matches location on liver
  deletion on average (0.48 vs 0.48; lower in 5/6 cases) and is worse on the pancreas in every case in
  both tests (ROAD gap 0.81 vs 0.93); it also uses the same perturbation (mean-value fill) as the deletion
  test, and its maps are coarse (48 mm).
- **Context.** For these cases the model needs surrounding anatomy: with only the organ visible it
  segments nothing in either organ. The liver needs about 15 mm of context; the pancreas needs about
  60 mm, and removing the other predicted structures lowers pancreas Dice from 0.90 to 0.80. Masked
  inputs are far from the training distribution, so this shows dependence on context, not which context
  the model uses.
- **Which neighbours matter (semantic occlusion).** Removing a single neighbouring structure barely
  changes the liver segmentation (1 − Dice at most 0.005; size-matched controls 0.000–0.001). For the
  pancreas the portal and splenic vein (0.057, about 1000 voxels), stomach (0.040), duodenum (0.031,
  about 1900 voxels) and the inferior vena cava (0.027) matter more than a hole of the same size
  elsewhere (0.000–0.005); the liver removal (0.033) is only slightly above its control (0.019). The effects
  are not additive: removing all other predicted structures at once lowers pancreas Dice by 0.10.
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

## Limitations and next steps

- 6 cases, one model (`--fast`, 3 mm), one organ-centred patch per organ. The numbers describe these
  cases; they are not estimates for TotalSegmentator in general.
- All cases come from Siemens scanners. The test split is very likely, but not confirmed by the authors,
  held out of the released weights ([docs/DATA.md](docs/DATA.md)).
- Removed voxels are set to the dataset mean (0 after normalisation, about −50 HU), also used for padding
  where the patch extends past the scan. Perturbed inputs are not re-clipped. Such inputs are out of
  distribution, which can drive the curves as much as the ranking does. ROAD ([Rong et al. 2022](https://arxiv.org/abs/2202.00449))
  reduces this with noisy linear imputation; this is a 3D variant (own implementation, 200 Jacobi
  iterations, noise level set once from the data), reported next to the mean-fill numbers, not in place of
  them. Wide holes (50% of the patch) are only roughly interpolated.
- Integrated Gradients is only approximately complete (error reported above); occlusion is coarse (48 mm);
  the viewer shows positive attributions only.
- Faithfulness is measured by removing voxels, which creates inputs the model never saw
  ([Hooker et al. 2019](https://arxiv.org/abs/1806.10758)).
- Related work and what is new here: [docs/RELATED.md](docs/RELATED.md).
- Location-matched null: the target mask comes from the trained model's prediction, so every map, also
  those of the randomised network, is computed for a target that already encodes location. Nearby
  anatomy and image edges beat the null in test 1; test 2 is what separates them. The "cases above all 5
  nulls" count is coarse: with 5 nulls a ranking with no real effect passes by luck in 1 of 6 cases, and the
  deterministic signed-distance control passed in 4/6 and 2/6 with a difference of 0.00, so read the
  differences first and the counts second (this is why Expected Gradients on the liver, +0.01, is labelled
  but not meaningful). The reading rule was fixed before the run; the thresholds (5/6, 2/6) are arbitrary.
  Integrated Gradients in the randomised network used 8 steps instead of 32, and the mean-fill columns
  were not computed for randomised maps. Edge-strength stratification was not run.
- The follow-up methods were added after the first results; with 15 CAM variants, 4 other attribution
  methods and two removal tests compared on 6 cases, differences of a few hundredths are not evidence.
- Next steps, not run: the full-resolution (1.5 mm) TotalSegmentator model, other open segmentation
  models, other noise levels and imputers for ROAD, more baselines for Expected Gradients, each compared
  against the distance baseline.

## Reproduce

```bash
uv sync                                         # Python 3.12; CUDA PyTorch on Windows, CPU on Linux (uv.lock)
uv run python scripts/fetch_cases.py --n 6      # ~150 MB via HTTP range reads into data/
uv run python scripts/check_pipeline.py data/s0013
uv run python scripts/run_case.py data/s0013 data/s0029 data/s0038 data/s0040 data/s0119 data/s0235  # ~40 min on an RTX 5060 Ti, ~5 h on CPU
uv run python scripts/aggregate.py              # results/summary.json, results/results.md
PYTHONPATH=scripts uv run python scripts/compare_devices.py runs/s0013_liver  # CPU vs GPU
PYTHONPATH=scripts uv run python scripts/gradcam_layers.py     # Grad-CAM per decoder stage, ~25 min
PYTHONPATH=scripts uv run python scripts/distance_baseline.py  # organ-distance baseline, ~5 min
PYTHONPATH=scripts uv run python scripts/cam_variants.py        # HiResCAM/LayerCAM, ~30 min (writes runs/*/extra_maps.npz)
PYTHONPATH=scripts uv run python scripts/expected_gradients.py  # ~20 min
PYTHONPATH=scripts uv run python scripts/road.py                # ~20 min, needs the two above
PYTHONPATH=scripts uv run python scripts/semantic_occlusion.py  # ~1 min
uv run python scripts/location_cpu.py                           # location share, seconds
PYTHONPATH=scripts uv run python scripts/location_null.py       # ~80 min (6.5 min per pair, 5 nulls), needs cam_variants
uv run python scripts/aggregate.py              # again, adds the follow-up tables
uv run python scripts/render_viewer.py          # site/data.json, site/img/
uv run pytest
```

Model weights (135 MB) download on first use into `weights/` (`TOTALSEG_HOME_DIR`). Data, weights and
per-case maps are not committed.

## Licence

Code: MIT. TotalSegmentator: Apache-2.0. Images in `site/img` are derived from the TotalSegmentator
dataset v2.0.1, Wasserthal et al., Radiology: AI 2023, CC BY 4.0.
