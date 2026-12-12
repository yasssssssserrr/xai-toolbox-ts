"""Test a published chest X-ray detector (YOLO26l trained on VinDr-CXR) on the NIH finding boxes.

Model: LawrenceBai/vinbigdata-cxr-yolo26l, base checkpoint (AGPL-3.0, as is the ultralytics library it needs).
The score cut-off is chosen on DEV images and everything is reported on the others.

usage: <xai-totalsegmentator venv python> detect.py
"""
import collections
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import classify
import fetch_xrays

HERE = Path(__file__).parent
WEIGHTS, OUT = HERE / "data" / "models" / "yolo26l-vinbig" / "best.pt", HERE / "runs" / "detect" / "yolo26"
SHA256 = "a9609fe7078b04a3e87b4940f4904792b0c7c3b79d6603f4bf37602ef51b0960"  # as printed on the model card
# every class the checkpoint may build; anything else in the file is refused by torch's weights_only loader
ALLOWED = {
    "ultralytics.nn.modules.block": "Attention Bottleneck C2PSA C3k C3k2 PSABlock SPPF",
    "ultralytics.nn.modules.conv": "Concat Conv DWConv",
    "ultralytics.nn.modules.head": "Detect",
    "ultralytics.nn.tasks": "DetectionModel",
    "torch.nn.modules.activation": "SiLU",
    "torch.nn.modules.batchnorm": "BatchNorm2d",
    "torch.nn.modules.container": "ModuleList Sequential",
    "torch.nn.modules.conv": "Conv2d",
    "torch.nn.modules.linear": "Identity",
    "torch.nn.modules.pooling": "MaxPool2d",
    "torch.nn.modules.upsampling": "Upsample",
}
CLASSES = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD", "Infiltration",
           "Lung Opacity", "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
           "Pulmonary fibrosis"]
# NIH finding -> detector class; VinDr has no pneumonia class
MATCH = {"Atelectasis": 1, "Cardiomegaly": 3, "Effusion": 10, "Infiltration": 6, "Mass": 8, "Nodule": 8, "Pneumothorax": 12}
SIDE, FLOOR, NMS_IOU, HIT_IOU, DEV = 1024, 0.01, 0.5, 0.4, 100
CUTOFFS = (0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def iou(a, b) -> float:
    """Boxes as (x0, y0, x1, y1)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def corners(box, width=1024, height=1024) -> tuple:
    """NIH (x, y, w, h) in pixels -> (x0, y0, x1, y1) in 0..1."""
    x, y, w, h = box
    return (x / width, y / height, (x + w) / width, (y + h) / height)


def usual_box(rows: list[dict], finding: str, patient: str):
    """The model-free baseline: median box of this finding over other patients."""
    others = [corners(r["box"]) for r in rows if r["finding"] == finding and r["patient"] != patient]
    return tuple(np.median(others, axis=0)) if others else None


# ---- model
def load_model():
    """The detector. forward(batch of (3, SIDE, SIDE) in 0..1) -> (raw, extras); raw is (B, 4 + classes, anchors)."""
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{WEIGHTS} is not the published checkpoint")
    os.environ.update(YOLO_OFFLINE="True", YOLO_AUTOINSTALL="False",  # never pip-install into the running venv
                      YOLO_CONFIG_DIR=str(HERE / "data" / "ultralytics"))
    sys.path.insert(0, str(HERE / "vendor"))
    import torch

    safe = [getattr(importlib.import_module(module), name) for module, names in ALLOWED.items() for name in names.split()]
    with torch.serialization.safe_globals(safe + [set, collections.OrderedDict]):
        ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = (ck.get("ema") or ck["model"]).float().eval()
    if [model.names[i] for i in range(len(model.names))] != CLASSES:
        raise SystemExit(f"unexpected classes: {model.names}")
    return model


def prepare(path):
    """(3, SIDE, SIDE) in 0..1. The NIH images are square, so there is no padding to undo."""
    import torch
    from PIL import Image

    a = np.array(Image.open(path), np.float32)
    a = a[..., 0] if a.ndim == 3 else a
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{path}: expected a square X-ray, got {a.shape}")
    t = torch.from_numpy(a / 255)[None, None]
    t = torch.nn.functional.interpolate(t, (SIDE, SIDE), mode="bilinear", antialias=True)
    return t[0].expand(3, -1, -1).clone()


def decode(raw):
    """raw (B, 4 + classes, anchors) -> boxes (B, anchors, 4) as (x0, y0, x1, y1) in 0..1, probabilities (B, classes, anchors)."""
    import torch

    cx, cy, w, h = (raw[:, :4].float() / SIDE).unbind(1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1), raw[:, 4:].float()


def predict(raw) -> list[tuple]:
    """One image: [(class id, score, (x0, y0, x1, y1))] above FLOOR after per-class NMS, best first."""
    from torchvision.ops import batched_nms

    boxes, prob = decode(raw[None])
    score, label = prob[0].max(0)
    keep = score > FLOOR
    score, label, boxes = score[keep], label[keep], boxes[0][keep]
    return [(int(label[i]), float(score[i]), tuple(float(v) for v in boxes[i]))
            for i in batched_nms(boxes, score, label, NMS_IOU)]


def split(rows: list[dict]) -> tuple[list, list]:
    """(dev, test) images, no patient in both."""
    images = sorted({r["image"] for r in rows})
    order = np.random.default_rng(0).permutation(len(images))
    patients = {images[i].split("_")[0] for i in order[:DEV]}
    dev = [i for i in images if i.split("_")[0] in patients]
    return dev, [i for i in images if i.split("_")[0] not in patients]


def evaluate(preds: dict, rows: list[dict], images: list[str], cutoff: float) -> dict:
    """Per NIH finding: boxes found (IoU >= HIT_IOU) by the detector's best box of that class and by the usual box.

    One guess each, so those two compare. found_any_box counts every box of the class with a score of at least cutoff."""
    out: dict = {}
    wanted = set(images)
    for r in rows:
        if r["image"] not in wanted or r["finding"] not in MATCH:
            continue
        truth, usual = corners(r["box"]), usual_box(rows, r["finding"], r["patient"])
        s = out.setdefault(r["finding"], {"boxes": 0, "found": 0, "found_any_box": 0, "usual": 0})
        same = [(score, b) for c, score, b in preds[r["image"]] if c == MATCH[r["finding"]] and score >= cutoff]
        s["boxes"] += 1
        s["found"] += bool(same) and iou(max(same)[1], truth) >= HIT_IOU
        s["found_any_box"] += any(iou(b, truth) >= HIT_IOU for _, b in same)
        s["usual"] += usual is not None and iou(usual, truth) >= HIT_IOU
    return out


def wrong_boxes(preds: dict, rows: list[dict], images: list[str], cutoff: float) -> dict:
    """Per detector class, on images where NIH boxed it: boxes drawn and boxes that miss every NIH box of that class.

    NIH boxes only some findings, so boxes on other images cannot be judged and are left out."""
    truth: dict = {}
    for r in rows:
        if r["finding"] in MATCH:
            truth.setdefault((r["image"], MATCH[r["finding"]]), []).append(corners(r["box"]))
    wanted, out = set(images), {}
    for (image, cls), boxes in truth.items():
        if image not in wanted:
            continue
        s = out.setdefault(CLASSES[cls], {"images": 0, "drawn": 0, "wrong": 0})
        drawn = [b for c, score, b in preds[image] if c == cls and score >= cutoff]
        s["images"] += 1
        s["drawn"] += len(drawn)
        s["wrong"] += sum(all(iou(b, t) < HIT_IOU for t in boxes) for b in drawn)
    return out


def f1(preds: dict, rows: list[dict], images: list[str], cutoff: float) -> float:
    found = evaluate(preds, rows, images, cutoff).values()
    tp = sum(s["found_any_box"] for s in found)
    missed = sum(s["boxes"] for s in found) - tp
    wrong = sum(s["wrong"] for s in wrong_boxes(preds, rows, images, cutoff).values())
    return 2 * tp / max(2 * tp + missed + wrong, 1)


def main() -> None:
    import torch

    rows = fetch_xrays.read_boxes(classify.DATA / "BBox_List_2017.csv")
    images = sorted({r["image"] for r in rows})
    dev, test = split(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model().to(device)
    preds: dict = {}
    with torch.no_grad():
        for n, name in enumerate(images):
            preds[name] = predict(model(prepare(classify.DATA / name)[None].to(device))[0][0].cpu())
            if n % 100 == 0:
                print(f"{n + 1}/{len(images)}", flush=True)
    by_cutoff = {c: f1(preds, rows, dev, c) for c in CUTOFFS}
    cutoff = max(by_cutoff, key=by_cutoff.get)
    counts = collections.Counter(CLASSES[c] for name in test for c, score, _ in preds[name] if score >= cutoff)
    result = {"cutoff": cutoff, "dev_f1": by_cutoff, "test_images": len(test),
              "findings": evaluate(preds, rows, test, cutoff), "wrong_boxes": wrong_boxes(preds, rows, test, cutoff),
              "detections_per_image": sum(counts.values()) / len(test), "detections_by_class": dict(counts)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(json.dumps(result, indent=1, default=int))
    (OUT / "predictions.json").write_text(json.dumps(preds))
    print(json.dumps(result, indent=1, default=int))


if __name__ == "__main__":
    main()
