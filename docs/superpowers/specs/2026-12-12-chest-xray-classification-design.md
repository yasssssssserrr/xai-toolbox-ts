# Design: chest X-ray classification as a second task

Status: waiting for approval. Date: 2026-12-12.

## Intent

TotalSegmentator was the first model, not the whole project. The toolbox should show the same kind of audit for other
problem types, starting with a well-known medical image classifier and methods such as Deep SHAP and LIME. It stays a
showcase of well-known models with stored results.

## Goals

- Classification next to segmentation, in the same site and viewer.
- Explanations from Grad-CAM, Integrated Gradients, Occlusion, LIME, KernelSHAP and Deep SHAP.
- Every method compared with a map that knows nothing about the model.

## Not in scope

- Loading your own model, or a plug-in interface.
- Upload or live recompute for X-rays.
- Training or fine-tuning, and any clinical claim.

## Approaches

| Approach | Trade-off | |
|---|---|---|
| Add a task to this toolbox | Reuses viewer, build and statistics; the code has to tell two tasks apart | **chosen** |
| Separate classification app | Simpler at first; two sites to maintain | |
| Generic model plug-in system | Flexible; would be designed around one example | |

## Model

TorchXRayVision `densenet121-res224-pc` (DenseNet121 trained on PadChest; weights 28 MB, CC BY 4.0; code Apache 2.0).

Why not the NIH or "all" weights: they were trained on NIH images, which are the test images here. The PadChest
weights never saw them, and their outputs cover the eight findings that have NIH boxes (NIH writes "Infiltrate", the
model "Infiltration").

Explanations target the raw output before the sigmoid and operating-point rescaling (`op_threshs = None`). The page
also shows the model's usual probability. The page repeats the library's "not for medical use" warning.

## Data

NIH ChestX-ray14, the images that have bounding boxes (under 1,000 images, eight findings; exact counts come from the
CSV). Source: the `alkzar90/NIH-Chest-X-ray-dataset` mirror on Hugging Face.

- Fetched one by one from the zip files with HTTP range requests, as `fetch_cases.py` does for CT. Estimated about
  350 MB plus the CSV; the full set is 45 GB and is not downloaded.
- NIH: "no restrictions on the use" of the images. The page and README link the NIH download site, cite Wang et al.
  (CVPR 2017) and name the NIH Clinical Center as provider.
- Google Cloud's copy is ruled out: it bills the downloader.

## Evaluation

Each image is explained for the finding its box names, whether or not the model detects it. Results are also reported
for the detected subset.

| Measure | Question |
|---|---|
| Attribution inside the box, and pointing game | Does the map land where the radiologist marked? |
| Deletion / insertion, ROAD | Does the model rely on the highlighted pixels? |
| Weight randomisation | Does the map depend on the trained weights? |

Reference map: where boxes for that finding usually sit, averaged over **other patients'** boxes. It never looks at
the image. Confidence intervals treat the patient, not the image, as the unit.

## Parts

| File | Change |
|---|---|
| `fetch_xrays.py` (new) | Download the CSV and the boxed images into `data/xray/` |
| `classify.py` (new) | Run the model and the six methods, write maps and scores to `runs/xray/` |
| `methods.json` | A `task` field per method; LIME, KernelSHAP, Deep SHAP entries |
| `build.py`, `analysis.py` | Add the classification task to `data.js`; reuse the statistics |
| `index.html` | Segmentation / Classification switch; finding instead of organ; box drawn on the image; one "main finding" box per task |
| `test_toolbox.py` | Box mapping to 224 px, reference map without the own patient, Deep SHAP completeness |

The viewer shows 10 images per finding (80 in total), chosen by fixed order, not by how good the maps look. Scores
use every boxed image.

Libraries: Captum (installed) provides all six methods. `torchxrayvision` (29 MB) is installed with
`--no-deps --target vendor/` inside this repo, so the TotalSegmentator environment is not changed. No `shap` or `lime`
package.

## Risks

- **Deep SHAP and in-place ReLU.** DenseNet uses in-place ReLU, which Captum's DeepLift can get wrong. Check that
  attributions add up to output minus baseline output; if they do not, make the ReLUs out-of-place, and if that still
  fails, use GradientShap and label it as such.
- **Small boxes and 224 px.** Nodules may cover only a few pixels; report box size next to the scores.
- **ROAD code** comes from the segmentation audit and was written for 3D volumes; confirm it works on a 1-slice volume
  or adapt it in `classify.py`.

## Left to the builder

Baselines and sample counts for LIME, KernelSHAP and occlusion (record them in `methods.json`), superpixel settings,
and the layout of the finding picker.
