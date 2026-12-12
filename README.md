# <img src="logo.svg" alt="" width="32" height="32"> Veriscope

See what a CT segmentation model looks at, and check whether the explanation can be trusted.

**[Live demo](https://xai-toolbox.amplify.app)** (stored results; live recompute and upload need a local clone).

A small web viewer for explanation maps of [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
(nnU-Net, `--fast`, 3 mm). Pick a case, an organ and a method, and compare the map with a simple distance-to-organ
reference. **Research demo, not for clinical use.**

This MVP ships three models, one each for segmentation, classification and detection, chosen in a bar at the top of the
viewer. Supporting other models is a possible extension and is not implemented.

[Documentation](https://xai-toolbox.amplify.app/docs.html): every control, dataset, method and score in plain words.

## Main finding

**No compared method beat a plain distance-to-organ map on ROAD**, a test of whether the model relies on the
highlighted voxels, in any of the 6 audited cases (liver and pancreas). The comparison fixes Grad-CAM and LayerCAM at
decoder stage 1 and includes Integrated Gradients, Expected Gradients and occlusion; LayerCAM came closest. Deletion
and insertion are more mixed. Grad-CAM at the last decoder stage, left out of the comparison, does score higher on
liver (0.81 against 0.76), but it mostly restates the model's own output.

![One case: CT, LayerCAM map and distance reference side by side](docs/local.png)

![All cases: mean attribution by distance to the organ surface, and consistency between cases](docs/global.png)

## Chest X-ray classification

A second task: TorchXRayVision DenseNet121 (trained on PadChest) explained on the NIH images that have a finding box,
with Grad-CAM, Integrated Gradients, occlusion, LIME, KernelSHAP and Deep SHAP ([live](https://xai-toolbox.amplify.app/xray.html)).

**Every method beats a map of where boxes usually sit on deletion, insertion and ROAD**, with Integrated Gradients
clearly ahead. **None beats it at landing inside the radiologist's box.** Averaged over 984 boxed findings from 726
patients; single findings differ. Not for medical use.

```powershell
uv pip install --no-deps --target vendor torchxrayvision==1.5.7
python fetch_xrays.py    # about 350 MB
python classify.py       # about an hour on an RTX 5060 Ti; resumes if interrupted
```

(`python` is the environment of the segmentation project.) Images: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC),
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

The usual box is one guess drawn without looking at the image, so compare it with "one guess". **The detector beats it
clearly on effusion, mass, nodule, infiltration and pneumothorax, but finds most of these only rarely, and it is far
behind on hearts** (its heart boxes match the NIH width but are shorter).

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

## What you can do

- **Compare methods:** Seg-Grad-CAM, HiResCAM, LayerCAM (4 layers each), Integrated Gradients, Expected Gradients
  and occlusion, on 18 CT cases: liver, pancreas, spleen, both kidneys, gallbladder, stomach, aorta, inferior vena
  cava and urinary bladder (where the scan contains them).
- **Judge them:** location, consistency between cases, and, for liver and pancreas, faithfulness (ROAD, deletion,
  insertion, weight randomisation) with 95% intervals against a distance baseline. See [docs/GLOBAL.md](docs/GLOBAL.md).
- **Recompute live** and **upload your own CT** (`.nii`, `.nii.gz`) when you run it locally. An upload offers every one
  of the model's 117 structures that it finds in the scan.

## Run locally

The toolbox reads saved runs, code and weights from a sibling `xai-totalsegmentator` folder, which is not part of
this repository. Put both folders side by side, then:

```powershell
..\xai-totalsegmentator\.venv\Scripts\python.exe build.py    # writes data.js and cases/
..\xai-totalsegmentator\.venv\Scripts\python.exe server.py   # then open http://127.0.0.1:8765/index.html
..\xai-totalsegmentator\.venv\Scripts\python.exe -m pytest test_toolbox.py
```

To add organs or cases, compute their maps first (about 30 s per organ on the GPU), then run `build.py` again:

```powershell
..\xai-totalsegmentator\.venv\Scripts\python.exe fetch_cases.py s0236                          # CT and masks into data/
..\xai-totalsegmentator\.venv\Scripts\python.exe precompute.py data\s0236 --organs spleen aorta
```

Set `XAI_DEVICE=cpu` to leave the GPU free. A plain static web server shows the stored maps without live recompute
or upload.

## How it works

| File | Role |
|---|---|
| `methods.json` | Method registry. Add an entry to add a method or layer option |
| `analysis.py` | Global analysis: distance profiles, consistency, statistics ([method and limits](docs/GLOBAL.md)) |
| `fetch_cases.py` | Downloads named dataset cases into `data/` |
| `precompute.py` | Computes maps for more organs or cases into `runs/` |
| `build.py` | Packs saved maps into `data.js` and one file per case, loaded on demand |
| `index.html` | The viewer, no framework and no external requests |
| `server.py` | Local only: live recompute and CT upload. It has no authentication; do not expose it |

On an RTX 5060 Ti, case s0013 liver: live LayerCAM takes about 7 s, and Seg-Grad-CAM reproduces the stored map
(correlation above 0.999).

## Limits

- 18 cases for maps and consistency, but only 6 for faithfulness. One fold of the `--fast` model. Treat the numbers as
  examples, not as a benchmark.
- "Inside organ" measures location, not faithfulness. Deletion and insertion were only tested for Seg-Grad-CAM,
  Integrated Gradients and occlusion, on liver and pancreas.
- Organs beyond liver and pancreas have no Expected Gradients, and no Dice unless a reference mask is present.
- Small or thin structures are only a few voxels wide at 3 mm; read their maps with care.
- NIfTI only, no DICOM. Uploaded scans have no reference segmentation, so no Dice.
- Slices are cropped to the organ and every 3rd one is kept.
- Not audited with a screen reader.

## Data

CT images: TotalSegmentator dataset v2.0.1, Wasserthal et al., *Radiology: Artificial Intelligence*, 2023,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cases s0013, s0029, s0038, s0040, s0119, s0235, s0236, s0244, s0291, s0308, s0311, s0423, s0440, s0441, s0450,
s0470, s0499 and s0505,
cropped, subsampled and overlaid with model outputs.
