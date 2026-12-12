# Chest X-ray Classification Implementation Plan

> **For agentic workers:** use superpowers:executing-plans. Executed natively in the session that wrote it.

**Goal:** audit six explanation methods on a chest X-ray classifier and show them next to the segmentation task.

**Architecture:** two new scripts (`fetch_xrays.py`, `classify.py`) write `xray_data.js` and `xray/<id>.js`; a second
page `xray.html` reads them. The segmentation code paths stay as they are. `analysis.t_ci` is reused.

**Tech Stack:** torch, Captum, scikit-image, TorchXRayVision 1.5.7 in `vendor/`, plain HTML.

**Spec:** `docs/superpowers/specs/2026-12-12-chest-xray-classification-design.md`

Departures from the spec, both to keep the diff small: the page is `xray.html` instead of branches in `index.html`,
and the X-ray methods are listed in `classify.py` instead of `methods.json`.

## Global Constraints

- Weights `densenet121-res224-pc`; explanations target the raw logit (`op_threshs = None`).
- Do not write into `../xai-totalsegmentator`. No `shap` or `lime` packages.
- Reference map = mean box of the same finding over other patients. Intervals use patients as the unit.
- 10 images per finding in the viewer, first by image file name. Scores use every boxed image.
- Page shows "not for medical use", the NIH link, Wang et al. (CVPR 2017) and the NIH Clinical Center.

## Review Focus

- CSV spelling `Infiltrate`, trailing commas: every row maps to a model finding or the run stops.
- Image that is RGBA or not 1024 px: first channel is used; box scales by the real width and height.
- Map with no positive value: inside-box share 0 and pointing miss, never NaN.
- Finding boxed for one patient only: reference map is empty and scores as above.
- Page opened before `classify.py` has run: says so instead of showing a blank view.

## Tasks

### 1. Data (`fetch_xrays.py`)
- [ ] `read_boxes(csv_path) -> list[dict]` with `image, patient, finding, box=(x,y,w,h)`; test on two literal CSV lines.
- [ ] Fetch CSV, then each boxed PNG by range request from the 12 zips into `data/xray/`; skip files present.

### 2. Geometry and reference (`classify.py`, pure functions, tests first)
- [ ] `box_mask(box, width, height, size=224) -> bool[size,size]`
- [ ] `prior_map(rows, finding, patient) -> float[224,224]` (empty when no other patient)
- [ ] `inside_box(amap, mask) -> float`, `pointing_hit(amap, mask) -> bool`

### 3. Model and methods (`classify.py`)
- [ ] `load_model()`; ReLUs out-of-place so DeepLift is valid.
- [ ] `explain(model, x, target) -> dict[str, float[224,224]]` for `gradcam, integrated_gradients, occlusion, lime,
  kernel_shap, deep_shap`.
- [ ] Deep SHAP completeness: |sum(attr) - (f(x) - f(baseline))| small on real images; else GradientShap, relabelled.

### 4. Scores
- [ ] Per image and method: inside box, pointing, deletion, insertion, ROAD gap; weight randomisation |Spearman|.
- [ ] `by_patient(values) -> t_ci`; difference to the reference map; also the detected subset (probability >= 0.5).

### 5. Page (`xray.html`, shared `style.css`)
- [ ] Task links on both pages; finding picker, image picker, methods, box outline, probability, tables, main finding.

### 6. Finish
- [ ] All tests, browser check at desktop and phone width, code review, README, commit, push, redeploy.
