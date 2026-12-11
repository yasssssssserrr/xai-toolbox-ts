# Related work

What exists, and what this repository adds. The search was about 15 web queries plus the
sources below (December 2026); it is not a systematic review.

## Methods used here

- **Sanity checks.** Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018,
  [arXiv:1810.03292](https://arxiv.org/abs/1810.03292). Cascading model randomisation and label
  randomisation; a map that barely changes when the weights are destroyed does not explain the model.
- **Seg-Grad-CAM.** Vinogradova, Dibrov, Myers, AAAI 2020 student abstract,
  [arXiv:2002.11434](https://arxiv.org/abs/2002.11434). Grad-CAM on the sum of class logits over a
  chosen pixel set (here: the organ's predicted mask).
- **Integrated Gradients.** Sundararajan, Taly, Yan, ICML 2017, [arXiv:1703.01365](https://arxiv.org/abs/1703.01365).
- **Deletion / insertion.** Petsiuk, Das, Saenko, *RISE*, BMVC 2018,
  [arXiv:1806.07421](https://arxiv.org/abs/1806.07421).
- **Related critiques.** ROAR (Hooker et al., NeurIPS 2019, [arXiv:1806.10758](https://arxiv.org/abs/1806.10758));
  Tomsett et al., *Sanity Checks for Saliency Metrics*, AAAI 2020 ([arXiv:1912.01451](https://arxiv.org/abs/1912.01451));
  Quantus toolkit (Hedström et al., JMLR 2023, [arXiv:2202.06861](https://arxiv.org/abs/2202.06861)).

## Explaining 3D medical segmentation

- **M3d-CAM** (Gotkowski et al., BVM 2021, [arXiv:2007.00453](https://arxiv.org/abs/2007.00453)): library for
  Grad-CAM-family maps on 3D classification and segmentation networks.
- **Agg²Exp** (Chrabaszcz et al., WACV 2025, [arXiv:2407.16653](https://arxiv.org/abs/2407.16653)): aggregates
  voxel attributions per anatomical structure and benchmarks their faithfulness. **Closest prior work.**
  It explains a Swin UNETR *trained on the TotalSegmentator dataset*, not the nnU-Net TotalSegmentator
  model, and reports gradient methods as more faithful than perturbation methods.
- **KernelSHAP for patch-based nnU-Net** (Brioso et al., 2026, [arXiv:2604.11775](https://arxiv.org/abs/2604.11775)):
  SHAP for an nnU-Net trained on the authors' own data, faithfulness via MoRF/LeRF curves; no model
  randomisation.
- **MiSuRe** (Hasany et al., 2024, [arXiv:2406.12173](https://arxiv.org/abs/2406.12173)): minimal sufficient
  input regions for segmentation.
- **Shortcut learning in medical segmentation** (Lin et al., MICCAI 2024, [arXiv:2403.06748](https://arxiv.org/abs/2403.06748)).
- **Sanity checks for object detectors** (2023, [arXiv:2306.02424](https://arxiv.org/abs/2306.02424)): randomisation
  tests adapted beyond classification.

## TotalSegmentator robustness

A 2024 study found high reproducibility of TotalSegmentator v2.0.1 across contrast phases
([J Digit Imaging Inform Med](https://link.springer.com/article/10.1007/s10278-024-01265-w)).
Lower Dice on paediatric CT has been reported (not verified at the source). No controlled
noise / resolution perturbation study of TotalSegmentator itself was found.

## What this repository adds

To our knowledge (not exhaustive), no published work applies Adebayo-style randomisation checks
together with deletion/insertion faithfulness and context-masking tests to the released nnU-Net
TotalSegmentator weights. This is a small audit of one model on a handful of cases, not a new
method. Not checked: Google Scholar / Semantic Scholar citations of Agg²Exp.
