"""Test the lapvqa-ad chest X-ray detector (dmusingu/lapvqa-ad, OWLv2 head) on the NIH finding boxes.

The author publishes only the head weights and a description, so the head is rebuilt here. What the description does
not fix (class order = VinDr ids, background last, 8 heads, activation, OWLv2 "ensemble" checkpoint) is an assumption.
The activation is chosen on DEV images and the scores are reported on the others.

usage: <xai-totalsegmentator venv python> detect.py
"""
import json
import sys
from pathlib import Path

import numpy as np

import classify
import fetch_xrays

HERE = Path(__file__).parent
HEAD, ENCODER, OUT = HERE / "data" / "models" / "lapvqa-owlv2.pt", HERE / "data" / "models" / "owlv2", HERE / "runs" / "detect"
CLASSES = ["Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "ILD", "Infiltration",
           "Lung Opacity", "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
           "Pulmonary fibrosis"]
# NIH finding -> detector class; VinDr has no pneumonia class
MATCH = {"Atelectasis": 1, "Cardiomegaly": 3, "Effusion": 10, "Infiltration": 6, "Mass": 8, "Nodule": 8, "Pneumothorax": 12}
SCORE, NMS_IOU, HIT_IOU, DEV = 0.1, 0.5, 0.4, 100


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
def features(encoder, pixels):
    """Patch features as OWLv2's own detector reads them: final layer norm, times the class token, normalised again.

    The description says only "patch tokens"; without these steps the head's boxes miss even the heart.
    """
    import torch

    x = encoder.vision_model.post_layernorm(encoder(pixel_values=pixels).last_hidden_state)
    return torch.nn.functional.layer_norm(x[:, 1:] * x[:, :1], x.shape[-1:], eps=1e-6)


def load_head(activation: str):
    import torch
    from torch import nn

    ck = torch.load(HEAD, map_location="cpu", weights_only=True)  # never unpickle arbitrary objects
    d = ck["d_model"]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            layer = dict(d_model=d, nhead=8, dim_feedforward=4 * d, batch_first=True, norm_first=True, activation=activation)
            self.vis_proj = nn.Linear(ck["vis_dim"], d)
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), ck["num_enc"], enable_nested_tensor=False)
            self.object_queries = nn.Parameter(torch.zeros(1, ck["num_queries"], d))
            self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), ck["num_dec"])
            self.class_head = nn.Linear(d, len(CLASSES) + 1)
            self.box_head = nn.Module()
            self.box_head.net = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))

        def forward(self, tokens):
            memory = self.encoder(self.vis_proj(tokens))
            q = self.decoder(self.object_queries.expand(len(tokens), -1, -1), memory)
            return self.class_head(q), self.box_head.net(q).sigmoid()

    head = Head()
    head.load_state_dict(ck["state_dict"])  # strict: a wrong layout fails here
    return head.eval()


def load_encoder():
    """(vision model, preprocessing function for one PNG path)."""
    sys.path.insert(0, str(HERE / "vendor"))
    import torch
    from PIL import Image
    from transformers import Owlv2VisionModel

    model, info = Owlv2VisionModel.from_pretrained(ENCODER, output_loading_info=True, use_kernels=False)
    if info["missing_keys"]:
        raise SystemExit(f"encoder weights missing: {sorted(info['missing_keys'])[:5]}")
    cfg = json.loads((ENCODER / "preprocessor_config.json").read_text())
    size = model.config.image_size
    mean, std = (torch.tensor(cfg[k]).view(3, 1, 1) for k in ("image_mean", "image_std"))

    def prepare(path):
        a = np.asarray(Image.open(path), np.float32)
        a = a[..., 0] if a.ndim == 3 else a
        t = torch.from_numpy(a / 255)[None, None]
        t = torch.nn.functional.interpolate(t, (size, size), mode="bilinear", antialias=True)
        return (t[0].expand(3, -1, -1) - mean) / std

    return model.eval(), prepare


def split(rows: list[dict]) -> tuple[list, list]:
    """(dev, test) images, no patient in both."""
    images = sorted({r["image"] for r in rows})
    order = np.random.default_rng(0).permutation(len(images))
    # the feature variant was found on the first 12 cardiomegaly boxes, so those patients are never test patients
    tuned = [r["image"] for r in rows if r["finding"] == "Cardiomegaly"][:12]
    patients = {i.split("_")[0] for i in tuned + [images[i] for i in order[:DEV]]}
    dev = [i for i in images if i.split("_")[0] in patients]
    return dev, [i for i in images if i.split("_")[0] not in patients]


def predict(logits, boxes) -> list[tuple]:
    """[(class id, score, (x0, y0, x1, y1))] above SCORE after per-class NMS."""
    import torch
    from torchvision.ops import batched_nms

    score, label = logits.softmax(-1)[:, :len(CLASSES)].max(-1)
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    keep = score > SCORE
    score, label, xyxy = score[keep], label[keep], xyxy[keep]
    return [(int(label[i]), float(score[i]), tuple(float(v) for v in xyxy[i]))
            for i in batched_nms(xyxy, score, label, NMS_IOU)]


def evaluate(preds: dict, rows: list[dict], images: list[str]) -> dict:
    """Per NIH finding: boxes found (IoU >= HIT_IOU) by the detector's best box of that class and by the usual box.

    One guess each, so the two compare. found_any_box counts every box of the class above SCORE."""
    out: dict = {}
    wanted = set(images)
    for r in rows:
        if r["image"] not in wanted or r["finding"] not in MATCH:
            continue
        truth, usual = corners(r["box"]), usual_box(rows, r["finding"], r["patient"])
        found = preds[r["image"]]
        s = out.setdefault(r["finding"], {"boxes": 0, "found": 0, "found_any_box": 0, "found_any_class": 0, "usual": 0})
        same = [(score, b) for c, score, b in found if c == MATCH[r["finding"]]]
        s["boxes"] += 1
        s["found"] += bool(same) and iou(max(same)[1], truth) >= HIT_IOU
        s["found_any_box"] += any(iou(b, truth) >= HIT_IOU for _, b in same)
        s["found_any_class"] += any(iou(b, truth) >= HIT_IOU for _, _, b in found)
        s["usual"] += usual is not None and iou(usual, truth) >= HIT_IOU
    return out


def main() -> None:
    import torch

    rows = fetch_xrays.read_boxes(classify.DATA / "BBox_List_2017.csv")
    images = sorted({r["image"] for r in rows})
    dev, test = split(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, prepare = load_encoder()
    encoder.to(device)
    heads = {a: load_head(a).to(device) for a in ("relu", "gelu")}
    preds: dict = {a: {} for a in heads}
    with torch.no_grad():
        for n, name in enumerate(images):
            tokens = features(encoder, prepare(classify.DATA / name)[None].to(device))
            for a, head in heads.items():
                logits, boxes = head(tokens)
                preds[a][name] = predict(logits[0].cpu(), boxes[0].cpu())
            if n % 100 == 0:
                print(f"{n + 1}/{len(images)}", flush=True)
    total = {a: sum(s["found"] for s in evaluate(preds[a], rows, dev).values()) for a in heads}
    best = max(total, key=total.get)
    counts: dict = {}
    for name in test:
        for c, _, _ in preds[best][name]:
            counts[CLASSES[c]] = counts.get(CLASSES[c], 0) + 1
    result = {"activation": best, "dev_found": total, "test_images": len(test), "findings": evaluate(preds[best], rows, test),
              "detections_per_image": sum(counts.values()) / len(test), "detections_by_class": counts}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(json.dumps(result, indent=1, default=int))
    (OUT / "predictions.json").write_text(json.dumps(preds[best]))
    print(json.dumps(result, indent=1, default=int))


if __name__ == "__main__":
    main()
