"""Explain the detector's correct detections with D-RISE, occlusion, Integrated Gradients and Grad-CAM.

Explains a detection that matches the NIH box (same class, IoU >= detect.HIT_IOU). The explained score is the best
query's class probability times its IoU with that detected box. Writes detect_data.js and detect/<finding>_<image>.js
(same layout as the classification files); per-image results are cached in runs/detect/ so a run continues.

usage: <xai-totalsegmentator venv python> detect_explain.py [--limit N]
"""
import argparse
import json

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import classify
import detect
import fetch_xrays
from classify import SIZE, inside_box, pointing_hit, positive, u8

OUT, RUNS = detect.HERE / "detect", detect.OUT / "explain"
# only the findings the detector finds often enough to explain; at most CAP images each
FINDINGS, CAP, SHOWN = ("Cardiomegaly", "Effusion", "Pneumothorax"), 30, 10
MASKS, GRID, OCC, IG_STEPS, BATCH = 500, 8, 14, 16, 8
FRACTIONS = np.linspace(0, 1, 11)

METHODS = [
    ("drise", "D-RISE", f"{MASKS} random masks, each weighted by how well the detection survives it."),
    ("occlusion", "Occlusion", f"Score drop when one cell of a {OCC}x{OCC} grid is blurred."),
    ("integrated_gradients", "Integrated Gradients", f"Gradients integrated in {IG_STEPS} steps from a blurred image."),
    ("gradcam", "Grad-CAM", "Gradient-weighted patch features of the image encoder (72x72)."),
]
METRICS = [("inside", "Share of attribution inside the box", "higher"), ("pointing", "Pointing game hit rate", "higher"),
           ("deletion", "Deletion (in blocks)", "lower"), ("insertion", "Insertion (in blocks)", "higher")]


def target_score(logits, boxes, cls: int, box) -> torch.Tensor:
    """(B,) best class-probability times IoU with `box` (x0, y0, x1, y1) over the queries."""
    prob = logits.float().softmax(-1)[..., cls]
    cx, cy, w, h = boxes.float().unbind(-1)
    x0, y0, x1, y1 = box
    ix = (torch.clamp(cx + w / 2, max=x1) - torch.clamp(cx - w / 2, min=x0)).clamp_min(0)
    iy = (torch.clamp(cy + h / 2, max=y1) - torch.clamp(cy - h / 2, min=y0)).clamp_min(0)
    inter = ix * iy
    iou = inter / (w * h + (x1 - x0) * (y1 - y0) - inter).clamp_min(1e-9)
    return (prob * iou).amax(-1)


def up(a: torch.Tensor, size: int) -> torch.Tensor:
    return torch.nn.functional.interpolate(a, (size, size), mode="bilinear")


def explain(forward, x, fill, seed: int) -> dict[str, np.ndarray]:
    """x, fill: (1,3,H,H) on the GPU. forward(batch) -> (B,) target score."""
    device, size = x.device, x.shape[-1]

    g = torch.Generator(device).manual_seed(seed)
    total, weight = torch.zeros(1, 1, SIZE, SIZE, device=device), torch.zeros(1, 1, SIZE, SIZE, device=device)
    with torch.no_grad():
        for start in range(0, MASKS, BATCH):
            n = min(BATCH, MASKS - start)
            cells = (torch.rand(n, 1, GRID + 1, GRID + 1, generator=g, device=device) < 0.5).float()
            cell = SIZE // GRID
            big = up(cells, (GRID + 1) * cell)
            shift = torch.randint(0, cell, (n, 2), generator=g, device=device).tolist()
            masks = torch.cat([big[i:i + 1, :, a:a + SIZE, b:b + SIZE] for i, (a, b) in enumerate(shift)])
            s = forward(fill + (x - fill) * up(masks, size))  # mask 1 keeps the image
            total += (s[:, None, None, None] * masks).sum(0, keepdim=True)
            weight += masks.sum(0, keepdim=True)
        drise = total / weight.clamp_min(1e-6)

        cells = torch.ones(OCC * OCC, 1, OCC, OCC, device=device)
        cells.view(OCC * OCC, -1).fill_diagonal_(0)
        hard = torch.nn.functional.interpolate(cells, (size, size), mode="nearest")
        full = forward(x)[0]
        drops = torch.cat([full - forward(fill + (x - fill) * hard[i:i + BATCH]) for i in range(0, OCC * OCC, BATCH)])
        occlusion = drops.view(1, 1, OCC, OCC)

    ig = torch.zeros_like(x)
    for k in range(IG_STEPS):
        point = (fill + (x - fill) * (k + 0.5) / IG_STEPS).requires_grad_(True)
        forward(point).sum().backward()
        ig += point.grad / IG_STEPS
    ig = (ig * (x - fill)).sum(1, keepdim=True)

    out = {"drise": drise - drise.median(), "occlusion": up(occlusion, SIZE), "integrated_gradients": torch.nn.functional.adaptive_avg_pool2d(ig, SIZE)}
    return {k: v.detach().float()[0, 0].cpu().numpy() for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only N targets (smoke run; writes no page data)")
    args = ap.parse_args()
    rows = fetch_xrays.read_boxes(classify.DATA / "BBox_List_2017.csv")
    preds = json.loads((detect.OUT / "predictions.json").read_text())

    targets = []  # (finding, row, detected box, probability)
    for finding in FINDINGS:
        chosen: dict = {}
        for r in sorted((r for r in rows if r["finding"] == finding), key=lambda r: r["image"]):
            hits = [(s, b) for c, s, b in preds[r["image"]]
                    if c == detect.MATCH[finding] and detect.iou(b, detect.corners(r["box"])) >= detect.HIT_IOU]
            if hits and r["image"] not in chosen:
                chosen[r["image"]] = (finding, r, max(hits)[1], max(hits)[0])
        targets += list(chosen.values())[:CAP]
    shown = {(f, t[1]["image"]) for f in FINDINGS for t in [t for t in targets if t[0] == f][:SHOWN]}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, prepare = detect.load_encoder()
    encoder.to(device).requires_grad_(False)
    activation = json.loads((detect.OUT / "eval.json").read_text())["activation"]
    head = detect.load_head(activation).to(device).requires_grad_(False)

    RUNS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    records = []
    for n, (finding, r, box, probability) in enumerate(targets[:args.limit]):
        stem = f"{finding}_{r['image'][:-4]}"
        cache, page = RUNS / f"{stem}.json", OUT / f"{stem}.js"
        predicted = [round(v * SIZE, 1) for v in (box[0], box[1], box[2] - box[0], box[3] - box[1])]
        if cache.exists() and (page.exists() or (finding, r["image"]) not in shown):
            old = json.loads(cache.read_text())
            if old["predicted"] == predicted:  # same detection, so the saved scores still apply
                records.append(old)
                continue
        x = prepare(classify.DATA / r["image"])[None].to(device)
        fill = torch.from_numpy(gaussian_filter(x.cpu().numpy(), (0, 0, 45, 45))).to(device)
        cls = detect.MATCH[finding]
        tokens_out: list = []

        def forward(batch):
            with torch.autocast(device, dtype=torch.bfloat16):
                tokens = detect.features(encoder, batch)
                tokens_out[:] = [tokens]
                logits, boxes = head(tokens)
            return target_score(logits, boxes, cls, box)

        maps = explain(forward, x, fill, seed=n)
        score = forward(x.clone().requires_grad_(True))
        tokens = tokens_out[0]
        grad = torch.autograd.grad(score.sum(), tokens)[0]
        cam = (tokens * grad.mean(1, keepdim=True)).sum(-1).clamp_min(0).float()
        side = int(cam.shape[-1] ** 0.5)
        maps["gradcam"] = up(cam.view(1, 1, side, side), SIZE)[0, 0].detach().cpu().numpy()
        maps = {k: positive(v) for k, v in maps.items()}
        maps["prior"] = classify.prior_map(rows, finding, r["patient"])

        mask = classify.box_mask(r["box"], 1024, 1024)
        scores = {}
        for name, amap in maps.items():
            # whole blocks with soft edges: single pixels swapped for blur break this detector by themselves
            cells = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(amap).float()[None, None], OCC).numpy().ravel()
            order = np.lexsort((np.random.default_rng(n).random(cells.size), -cells))
            rank = torch.from_numpy(np.argsort(order).reshape(OCC, OCC)).to(device)
            top = torch.stack([rank < f * cells.size for f in FRACTIONS[1:-1]]).float()[:, None]
            with torch.no_grad():
                top = up(top, x.shape[-1])
                steps = range(0, len(top), BATCH)
                deletion = torch.cat([forward(x * (1 - top[i:i + BATCH]) + fill * top[i:i + BATCH]) for i in steps])
                insertion = torch.cat([forward(x * top[i:i + BATCH] + fill * (1 - top[i:i + BATCH])) for i in steps])
            scores[name] = {"inside": inside_box(amap, mask), "pointing": pointing_hit(amap, mask),
                            "deletion": float(deletion.mean()), "insertion": float(insertion.mean())}
        rec = {"finding": finding, "image": r["image"], "patient": r["patient"], "score": probability, "detected": True,
               "box": [[round(v * SIZE / 1024, 1) for v in r["box"]]],
               "predicted": predicted,
               "scores": scores}
        if (finding, r["image"]) in shown:
            grey = classify.load_image(classify.DATA / r["image"])[0][0, 0].numpy()
            volumes = {"ct": u8((grey + 1024) / 2048 * 255), "maps": {k: u8(v * 255) for k, v in maps.items()}}
            page.write_text(f"(window.XRAY_CASES=window.XRAY_CASES||{{}})[{json.dumps(stem)}]={json.dumps(volumes)};",
                            encoding="utf-8")
        cache.write_text(json.dumps(rec))
        records.append(rec)
        print(f"{n + 1}/{len(targets)} {finding} {r['image']}", flush=True)

    if args.limit:
        print(json.dumps(records[0]["scores"], indent=1))
        return
    methods = METHODS + [("prior", classify.REFERENCE[1], classify.REFERENCE[2])]
    findings = sorted({r["finding"] for r in records})
    groups = [("all", records)] + [(f, [r for r in records if r["finding"] == f]) for f in findings]
    data = {
        "methods": [list(m) for m in methods], "metrics": METRICS, "findings": findings,
        "stats": {key: {"targets": len(rs), "patients": len({r["patient"] for r in rs}), "detected": len(rs),
                        "all": classify.summary(rs, methods, METRICS), "found": None} for key, rs in groups},
        "images": {f: [{k: r[k] for k in ("image", "score", "detected", "box", "predicted", "scores")}
                       for r in records if r["finding"] == f and (f, r["image"]) in shown] for f in findings},
    }
    (detect.HERE / "detect_data.js").write_text("window.XRAY=" + json.dumps(data) + ";", encoding="utf-8")
    print("wrote detect_data.js")


if __name__ == "__main__":
    main()
