# <img src="logo.png" alt="" width="32" height="32"> Veriscope

Veriscope draws heat maps of what a medical imaging model looks at, and tests whether those maps can be trusted.

[Live demo](https://xai-toolbox.amplify.app). It shows stored results. To recompute a map or upload a scan, clone the project.

The CT viewer explains [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
(nnU-Net, `--fast`, 3 mm). Pick a case, an organ and a method, and compare the map with a simple map of the distance to
the organ. This is a research demo, not for clinical use.

There are four models, one each for segmentation, classification, detection and ultrasound classification. You choose one in the bar at the top of
the viewer. The project does not support other models yet.

[Documentation](https://xai-toolbox.amplify.app/docs.html): every control, dataset, method and score in plain words.

## Scorecard

`scorecard.html` compares every method with its location-only reference across the four tasks, and each viewer page says
for the case on screen whether the model relies on what the map marks. A method counts as better or worse only when the
95% interval of the paired difference excludes zero. The comparisons are not corrected for their number.

![Scorecard: each method marked better, worse or no clear difference against the location-only reference, liver and pancreas](docs/scorecard.png)

## Main finding

On average, no compared method beat a plain distance-to-organ map on ROAD, a test of whether the model relies on the
highlighted voxels, on liver or pancreas (18 cases each). LayerCAM came closest; it beat the distance map in 1 of 18
liver cases, and occlusion did in 1 of 18 pancreas cases. The comparison fixes Grad-CAM, LayerCAM and HiResCAM at
decoder stage 1 and includes Integrated Gradients, Expected Gradients and occlusion.

The layer matters. Outside the fixed comparison, Grad-CAM at the last decoder stage beats the distance map on liver in
18 of 18 cases (0.80 against 0.76), though it follows the model's own output closely, and LayerCAM at decoder stage 0
roughly equals it on pancreas (0.930 against 0.931, better in 10 of 18). The tests also disagree: ROAD and deletion
favour the distance map, while on insertion Integrated Gradients and Expected Gradients beat it in 16 to 18 of 18 cases.

![One case: CT, LayerCAM map and distance reference side by side](docs/local.png)

![All cases: mean attribution by distance to the organ surface, and consistency between cases](docs/global.png)

## Chest X-ray classification

A second task: TorchXRayVision DenseNet121 (trained on PadChest) explained on the NIH images that have a finding box,
with Grad-CAM, Finer-CAM ([CVPR 2025](https://arxiv.org/abs/2501.11309)), Integrated Gradients, occlusion, LIME, KernelSHAP and Deep SHAP ([live](https://xai-toolbox.amplify.app/xray.html)).

Every method beats a map of where boxes usually sit on deletion, insertion and ROAD, with Integrated Gradients
clearly ahead. None beats it at landing inside the radiologist's box. Finer-CAM did not improve on Grad-CAM here: the
same share inside the box (14%), a lower hit rate (24% against 29%) and weaker ROAD (0.08 against 0.12). It still beats the map on deletion and ROAD, but on insertion only by a hair, and not on
the images where the model detects the finding. Averaged over 984 boxed findings from 726
patients; single findings differ. Not for medical use.

```powershell
uv pip install --no-deps --target vendor torchxrayvision==1.5.7
python fetch_xrays.py    # about 350 MB
python classify.py       # about an hour on an RTX 5060 Ti; resumes if interrupted
```

(`python` is `study\.venv\Scripts\python.exe`.) Images: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC),
provided by the NIH Clinical Center (Wang et al., ChestX-ray8, CVPR 2017), fetched from a Hugging Face mirror. Model
weights CC BY 4.0.

![Classification page: one enlarged heart with the radiologist's box, its Grad-CAM map and the usual-box reference](docs/classification.png)

## Chest X-ray detection

A third task: a published [YOLO26l detector trained on VinDr-CXR](https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l)
([its code](https://github.com/NextBai/chesteye), base checkpoint only), tested on the NIH boxes, with D-RISE,
occlusion, Integrated Gradients and Grad-CAM ([live](https://xai-toolbox.amplify.app/detect.html)).

![Detection page: radiologist's and detector's boxes on one enlarged heart, its D-RISE map and the usual-box reference](docs/detection.png)

Boxes found (same finding, overlap at least 0.4) on 734 images. "One guess" takes the highest-scoring box of that
finding; "any box" accepts any of its boxes above the score cut-off of 0.02, chosen on 100 other patients.

| Finding | One guess | Any box | Usual box |
|---|---|---|---|
| Effusion | 22 of 126 | 41 | 0 |
| Mass | 21 of 68 | 28 | 0 |
| Nodule | 19 of 71 | 32 | 0 |
| Infiltration | 20 of 100 | 20 | 9 |
| Pneumothorax | 15 of 82 | 18 | 6 |
| Atelectasis | 6 of 156 | 7 | 6 |
| Enlarged heart | 71 of 115 | 75 | 109 |

The usual box is one guess drawn without looking at the image, so compare it with "one guess". The detector beats it
clearly on effusion, mass, nodule, infiltration and pneumothorax, but finds most of these only rarely, and it is far
behind on hearts (its heart boxes match the NIH width but are shorter).

Wrong boxes, counted only on images where NIH boxed that finding (NIH does not box everything):

| Detector class | Boxes drawn | Miss the NIH box |
|---|---|---|
| Effusion | 325 | 271 |
| Nodule/Mass | 459 | 396 |
| Pneumothorax | 80 | 56 |
| Infiltration | 65 | 43 |
| Enlarged heart | 121 | 35 |
| Atelectasis | 39 | 30 |

Occlusion, D-RISE and Integrated Gradients beat the location-only map on average; Grad-CAM does not. Deletion barely
separates the first three, and D-RISE and occlusion are built from the same block hiding that the tests use.
The model and the `ultralytics` library are AGPL-3.0. Not for medical use.

```powershell
uv pip install --no-deps --target vendor ultralytics==8.4.235 opencv-python-headless==5.1.0.95 ultralytics-thop psutil
python detect.py           # a few minutes on an RTX 5060 Ti
python detect_explain.py
```

Before running, put the checkpoint (`runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt` in the model repository,
53 MB) at `data/models/yolo26l-vinbig/best.pt`. `detect.py` checks its SHA-256 and loads it with PyTorch's restricted
loader.

## Ultrasound classification

A fourth task: benign or malignant breast tumour on [BUS-BRA](https://zenodo.org/records/8231412) ultrasound images, from the
frozen [USFM](https://github.com/openmedlab/USFM) ViT-B (Jiao et al., *Medical Image Analysis* 96, 2024) and one linear
layer trained on its 768 features. Nothing in USFM is fine-tuned. The network is written in plain torch (no mmcv, no mmsegmentation)
and reproduces the official classification network's features to 2e-6; input handling is the official one (224 px,
bicubic, ImageNet mean and std). Patients are split 70/15/15 with seed 0, and the decision threshold and the linear
layer's penalty are chosen on the validation patients only.

Test result (159 patients, 279 images): AUC 0.74, 95% interval 0.66 to 0.82 (bootstrap over patients). Sensitivity 0.62 and specificity
0.74 at the validation threshold. This is a weak classifier, and the explanations describe it, not ultrasound diagnosis.

Explanations of the malignant score, on the test images only: Grad-CAM on the ViT's patch tokens (last block), Integrated Gradients and
occlusion, scored with classify.py's own functions against the drawn tumour outline, with a reference map of where tumours
were in the training patients. Intervals are over patients. All three methods beat the reference on deletion and ROAD, and
Grad-CAM and Integrated Gradients also on insertion (occlusion is not clearly different). None beats it at landing inside the
tumour: 9%, 9% and 14% of the map is inside the outline, against 28% for the reference. Not for medical use.

```powershell
python ultrasound.py             # features, linear layer, test AUC (about 3 minutes on a CPU)
python ultrasound.py --explain   # maps and scores for the test images (about 10 minutes on an RTX 5060 Ti)
```

**Licences and limits.** USFM's weights are CC BY-NC 4.0: non-commercial use only, which also limits this task. BUS-BRA is CC BY 4.0;
it must be cited as Gómez-Flores, Gregorio-Calas and Pereira, *BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis
Systems*, Medical Physics 51, 3110-3123, 2024, [doi 10.1002/mp.16812](https://doi.org/10.1002/mp.16812). USFM's pretraining images (about two million) are
not listed, so **overlap with BUS-BRA cannot be ruled out**. `USFM_latest.pth` (Google Drive) is not committed; `usfm.py` checks its SHA-256
(pinned from the file as first downloaded, since Drive publishes no hash) and loads it with PyTorch's restricted loader. The checkpoint has
no weights for the official `fc_norm`, so it is a LayerNorm without parameters, which is what the official code starts from; unused checkpoint
keys are `mask_token`, `norm.weight` and `norm.bias`. Put the file at `data/models/usfm/USFM_latest.pth` and unzip BUS-BRA into `data/bus_bra/`.

## What you can do

- Compare methods: Seg-Grad-CAM, HiResCAM, LayerCAM (4 layers each), Integrated Gradients, Expected Gradients
  and occlusion, on 18 CT cases: liver, pancreas, spleen, both kidneys, gallbladder, stomach, aorta, inferior vena
  cava and urinary bladder (where the scan contains them).
- Judge them by location, consistency between cases, and, for liver and pancreas, faithfulness (ROAD, deletion,
  insertion, weight randomisation) with 95% intervals against a distance baseline. See [docs/GLOBAL.md](docs/GLOBAL.md).
- Recompute maps live and upload your own CT (`.nii`, `.nii.gz` or a `.zip` of one DICOM
  series) when you run it locally. An upload offers every one
  of the model's 117 structures that it finds in the scan.

## Run locally

The toolbox uses the code, results and Python environment in [`study/`](study/README.md), the experiments that test
whether the explanations are faithful. Saved runs, CT scans and weights are not committed; the study's README shows how
to recompute them. Create the environment once:

```powershell
uv sync --directory study
```

Then, from this folder:

```powershell
study\.venv\Scripts\python.exe build.py    # writes data.js and cases/
study\.venv\Scripts\python.exe server.py   # then open http://127.0.0.1:8765/index.html
study\.venv\Scripts\python.exe -m pytest test_toolbox.py
```

To add organs or cases, compute their maps first (about 30 s per organ on the GPU), then run `build.py` again:

```powershell
study\.venv\Scripts\python.exe fetch_cases.py s0236                          # CT and masks into data/
study\.venv\Scripts\python.exe precompute.py data\s0236 --organs spleen aorta
```

Set `XAI_DEVICE=cpu` to leave the GPU free. A plain static web server shows the stored maps without live recompute
or upload.

## Deploy the online demo

The demo is static files on AWS Amplify. After the data is generated (`build.py`, `classify.py`, `detect_explain.py`,
`ultrasound.py --explain`), make the zip and deploy it:

```powershell
study\.venv\Scripts\python.exe make_deploy_zip.py
aws amplifygen3 deploy --prebuilt veriscope_deploy.zip --app xai-toolbox -e production
```

Use `make_deploy_zip.py` and not another zip tool: a zip written on Windows with backslashes unpacks as files named
`cases\x.js`, and every data file then answers 404. On some home connections `deploy` stops after 42 seconds with "The
upload did not complete" (its upload has a 30-second limit). Running the same command from AWS CloudShell, where the
upload takes a second, avoids that.

## How it works

| File | Role |
|---|---|
| `methods.json` | Method registry. Add an entry to add a method or layer option |
| `analysis.py` | Global analysis: distance profiles, consistency, statistics ([method and limits](docs/GLOBAL.md)) |
| `fetch_cases.py` | Downloads named dataset cases into `data/` |
| `audit.py` | Faithfulness tests for every liver and pancreas run, Expected Gradients for the other organs |
| `precompute.py` | Computes maps for more organs or cases into `runs/` |
| `build.py` | Packs saved maps into `data.js` and one file per case, loaded on demand |
| `index.html` | The viewer, no framework and no external requests |
| `server.py` | Local only: live recompute and CT upload. It has no authentication; do not expose it |
| `make_deploy_zip.py` | Zips the site for Amplify with forward-slash paths |

On an RTX 5060 Ti, case s0013 liver: live LayerCAM takes under a second once the first request has loaded
the model, and Seg-Grad-CAM reproduces the stored map
(correlation above 0.999).

## Limits

- One fold of the 3 mm `--fast` model and 18 test cases. Treat the numbers as examples, not as a benchmark.
- Faithfulness tests (ROAD, deletion, insertion, weight randomisation) cover liver and pancreas only. The other organs
  have maps, Expected Gradients and consistency.
- Organs without a reference mask have no Dice. Uploaded scans never have one.
- All 117 structures were checked against the reference masks on 32 test scans of different body regions (2,211 pairs of
  scan and structure): mean Dice 0.91, and 94% of pairs reach 0.8. The model misses kidney cysts, and it is weaker where a
  scan shows only part of a structure, as in heart, neck or leg scans.
- Maps explain one block of about 34 x 34 x 38 cm. Structures longer than that, such as the spinal cord, are only partly
  covered. For uploads, the viewer warns when the block's mask covers less than 90% of what the whole scan shows.
- If the server is closed while it segments an upload, delete that upload's folder in `uploads/` by hand.
- Small or thin structures are only a few voxels wide at 3 mm. The viewer warns when the thickest part is 15 mm or less.
- DICOM upload takes a `.zip` of one CT series and, like all uploads, works only with the local server.
- Slices are cropped to the organ and every 3rd one is kept. Set `XAI_Z_STEP=1` before `build.py` to keep them all.
- Checked with an automated accessibility audit, not by a person using a screen reader.

## Data

CT images: TotalSegmentator dataset v2.0.1, Wasserthal et al., *Radiology: Artificial Intelligence*, 2023,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cases s0013, s0029, s0038, s0040, s0119, s0235, s0236, s0244, s0291, s0308, s0311, s0423, s0440, s0441, s0450,
s0470, s0499 and s0505,
cropped, subsampled and overlaid with model outputs.

## Licence

The code in this repository is [MIT](LICENSE). That does not cover what it uses:

- TotalSegmentator: Apache-2.0.
- `detect.py` and `detect_explain.py` use the `ultralytics` library and a YOLO26l checkpoint, both AGPL-3.0. Using or
  sharing them together with that code follows the AGPL.
- Images and other model weights keep their own terms, given in the sections above.
- `usfm.py` and `ultrasound.py` use USFM's weights (CC BY-NC 4.0, non-commercial only) and BUS-BRA (CC BY 4.0).
