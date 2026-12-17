"""Ultrasound classification: benign vs malignant breast tumour on BUS-BRA, from the frozen USFM ViT-B and one linear layer.

Data: BUS-BRA, Gomez-Flores, Gregorio-Calas and Pereira, Medical Physics 51, 3110-3123, 2024, doi 10.1002/mp.16812
(CC BY 4.0, https://zenodo.org/records/8231412). Weights: USFM (CC BY-NC 4.0, non-commercial), see usfm.py.
Research only, not for medical use.

usage: <study venv python> ultrasound.py
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

import usfm

HERE = Path(__file__).parent
DATA, RUNS = HERE / "data" / "bus_bra" / "BUSBRA", HERE / "runs" / "ultrasound"
SEED = 0
FRACTIONS = (0.70, 0.15, 0.15)  # patients in train, validation, test
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # L2 strength of the linear layer, chosen on validation
BOOTSTRAPS = 2000


# ---- statistics (no model needed)
def auc(y, score) -> float:
    """Area under the ROC curve: the chance that a random malignant image scores above a random benign one (ties count half)."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if y.all() or not y.any():
        raise ValueError("AUC needs both classes")
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    start = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(score)]
    for lo, hi in zip(start[:-1], start[1:]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2  # tied scores share the mean of their ranks (1-based)
    n_pos = int(y.sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


def bootstrap_auc(y, score, patients, n: int = BOOTSTRAPS, seed: int = SEED) -> dict:
    """AUC and its 95% percentile interval, resampling whole patients (their images stay together)."""
    y, score, patients = np.asarray(y, bool), np.asarray(score, float), np.asarray(patients)
    ids, inverse = np.unique(patients, return_inverse=True)
    rows = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng, draws = np.random.default_rng(seed), []
    while len(draws) < n:
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[pick].any() and not y[pick].all():
            draws.append(auc(y[pick], score[pick]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"auc": auc(y, score), "lo": float(lo), "hi": float(hi), "patients": len(ids), "images": len(y), "bootstraps": n}


def split_patients(patients, fractions=FRACTIONS, seed: int = SEED) -> np.ndarray:
    """Per image: 0 train, 1 validation, 2 test. Every patient lands in exactly one part, so no patient is in two."""
    ids = np.unique(np.asarray(patients))
    order = np.random.default_rng(seed).permutation(len(ids))
    cut = np.cumsum([round(f * len(ids)) for f in fractions[:2]])
    part = np.empty(len(ids), int)
    part[order[:cut[0]]], part[order[cut[0]:cut[1]]], part[order[cut[1]:]] = 0, 1, 2
    return part[np.searchsorted(ids, np.asarray(patients))]


def youden_threshold(y, score) -> float:
    """The score cut that maximises sensitivity + specificity - 1 on the data given (validation only)."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    cuts = np.unique(score)
    j = [(score[y] >= c).mean() + (score[~y] < c).mean() - 1 for c in cuts]
    return float(cuts[int(np.argmax(j))])


def fit_linear(x, y, penalty: float):
    """One linear layer (weights, bias) trained with the logistic loss and an L2 penalty on standardised features.

    Class weights make benign and malignant count equally. The standardisation is folded into the layer, so the result is
    a single affine map from the raw 768 features to a logit.
    """
    import torch

    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    mean, sd = x.mean(0), x.std(0).clamp_min(1e-8)
    z = (x - mean) / sd
    weight = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    w, b = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True), torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (weight * torch.nn.functional.softplus(-(2 * y - 1) * (z @ w + b))).mean() + penalty * (w ** 2).sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    w_raw = (w / sd).detach()
    return w_raw.numpy(), float(b.detach() - (w_raw * mean).sum())


# ---- data
def read_table(path: Path = DATA / "bus_data.csv") -> list[dict]:
    """One dict per image: id, patient, malignant. The patient is the table's Case column; without it we stop."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"ID", "Case", "Pathology"} <= set(rows[0]):
        raise SystemExit(f"{path}: cannot identify patients (expected ID, Case, Pathology columns)")
    bad = {r["Pathology"] for r in rows} - {"benign", "malignant"}
    if bad or any(not r["Case"] for r in rows):
        raise SystemExit(f"{path}: unexpected Pathology {bad} or an image without a Case")
    return [{"id": r["ID"], "patient": r["Case"], "malignant": r["Pathology"] == "malignant"} for r in rows]


def probe(x, y, parts) -> dict:
    """Fit the linear layer on train, pick its penalty on validation AUC and the threshold on validation; no test data used."""
    best = None
    for penalty in PENALTIES:
        w, b = fit_linear(x[parts == 0], y[parts == 0], penalty)
        score = auc(y[parts == 1], x[parts == 1] @ w + b)
        if best is None or score > best[0]:
            best = (score, penalty, w, b)
    val_auc, penalty, w, b = best
    threshold = youden_threshold(y[parts == 1], x[parts == 1] @ w + b)
    return {"penalty": penalty, "val_auc": val_auc, "threshold": threshold, "w": w, "b": b}


# ---- explanations (the classifier is the frozen USFM backbone plus the linear layer of checkpoint 1)
import classify  # the scores below are classify.py's own functions, so both pages measure the same way

SIZE, PER_CLASS = 224, 10  # images per class that get a page with maps
WINDOW, STRIDE, IG_STEPS = 32, 16, 32  # as in classify.py
CLASSES = ("Malignant", "Benign")  # the true class of an image; the explained output is always the malignant score
METHODS = [
    ("gradcam", "Grad-CAM", "Reads the patch tokens after the last transformer block, the layer just before pooling (14 x 14 squares, enlarged)."),
    ("integrated_gradients", "Integrated Gradients", f"Turns a blurred image into the real one in {IG_STEPS} steps and adds up how each point changes the malignant score."),
    ("occlusion", "Occlusion", f"Blurs one {WINDOW} px square at a time and measures how much the malignant score drops."),
]
REFERENCE = ("prior", "Where tumours usually are (reference)",
             "Where tumours were in the training patients. It never looks at the image.")
METRICS = classify.METRICS


def load_gray(path, size: int = SIZE):
    """(1, 1, size, size) in 0..1: the one channel of the image after the official bicubic resize. Colour images are refused."""
    import torch
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255
    if not (a[..., 0] == a[..., 1]).all() or not (a[..., 0] == a[..., 2]).all():
        raise SystemExit(f"{path} is not grayscale")
    return torch.from_numpy(a[..., 0].copy())[None, None]


def mask_path(image_id: str) -> Path:
    return DATA / "Masks" / (image_id.replace("bus_", "mask_") + ".png")


def load_mask(path, size: int = SIZE) -> np.ndarray:
    """Tumour outline as a boolean (size, size) mask, stretched like the image."""
    from PIL import Image

    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST)) > 127


def box_of(mask: np.ndarray) -> list:
    """[x, y, w, h] of the mask, for drawing only; every score uses the mask itself."""
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def usual_map(masks) -> np.ndarray:
    """Share of the given tumours that cover each pixel."""
    return np.mean(list(masks), axis=0)


def make_net(backbone, w, b, threshold: float):
    """(B, 1, H, W) gray image in 0..1 -> (B, 1) malignant logit, shifted so that 0 is the decision threshold (sigmoid 0.5)."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.head = backbone, nn.Linear(len(w), 1)
            self.head.weight.data = torch.as_tensor(w, dtype=torch.float32)[None].clone()
            self.head.bias.data = torch.tensor([b - threshold], dtype=torch.float32)
            for name, v in (("mean", usfm.MEAN), ("std", usfm.STD)):
                self.register_buffer(name, torch.tensor(v)[None, :, None, None])

        def logit_and_tokens(self, x):
            tokens = self.backbone.tokens((x.expand(-1, 3, -1, -1) - self.mean) / self.std)
            return self.head(self.backbone.fc_norm(tokens[:, 1:].mean(1))), tokens

        def forward(self, x):
            return self.logit_and_tokens(x)[0]

    return Net().eval()


def gradcam(net, x):
    """Grad-CAM on ViT tokens: the patch tokens after the last block are the feature map (side x side), weighted by the
    mean gradient of the malignant logit over the patches, summed over channels, ReLU, enlarged."""
    import torch
    from torch.nn import functional as F

    x = x.clone().requires_grad_(True)
    logit, tokens = net.logit_and_tokens(x)
    (grad,) = torch.autograd.grad(logit.sum(), tokens)
    side = net.backbone.side
    act, grad = (t[:, 1:].transpose(1, 2).reshape(len(x), -1, side, side) for t in (tokens.detach(), grad))
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
    return F.interpolate(cam, x.shape[-2:], mode="bilinear")


def explain(net, x, only=None) -> dict[str, np.ndarray]:
    """Signed attribution per method for the malignant logit."""
    from captum import attr

    base = classify.blur(x)
    run = {
        "gradcam": lambda: gradcam(net, x),
        "integrated_gradients": lambda: attr.IntegratedGradients(net).attribute(
            x, baselines=base, target=0, n_steps=IG_STEPS, internal_batch_size=16),
        "occlusion": lambda: attr.Occlusion(net).attribute(
            x, (1, WINDOW, WINDOW), strides=(1, STRIDE, STRIDE), baselines=base, target=0, perturbations_per_eval=64),
    }
    return {k: f().detach()[0, 0].cpu().numpy() for k, f in run.items() if not only or k in only}


def randomise(net, seed: int = 0):
    """A copy with the weights of every layer re-drawn (backbone and linear layer), for the weight randomisation test.

    The layer-scale vectors and the query/value biases keep their trained values; every matrix around them is new."""
    import copy

    import torch

    broken = copy.deepcopy(net)
    torch.manual_seed(seed)
    for mod in broken.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    for name, p in broken.named_parameters():
        if name.endswith(("relative_position_bias_table", "cls_token")):
            torch.nn.init.normal_(p, std=0.02)  # parameters that are not inside a layer with reset_parameters
    return broken


def evaluate(net, x, mask, prior, seed: int, broken=None) -> dict:
    """Scores of every method and of the reference for one image; with `broken`, also the weight randomisation score."""
    from scipy.stats import spearmanr

    maps = {k: classify.positive(v) for k, v in explain(net, x).items()}
    maps["prior"] = prior
    scores = {k: {"inside": classify.inside_box(v, mask), "pointing": classify.pointing_hit(v, mask),
                  **classify.faithfulness(net, x, v, 0, 0.5, seed)} for k, v in maps.items()}
    if broken is not None:
        for k, v in explain(broken, x).items():
            a, b = maps[k].ravel(), classify.positive(v).ravel()
            scores[k]["randomised"] = abs(float(spearmanr(a, b).statistic)) if a.std() > 0 and b.std() > 0 else 0.0
    return {"maps": maps, "scores": scores}


# ---- run
def load_table_and_split():
    rows = read_table()
    patients = np.array([r["patient"] for r in rows])
    y = np.array([r["malignant"] for r in rows])
    return rows, patients, y, split_patients(patients)


def train_probe() -> None:
    """Checkpoint 1: features, linear layer, test AUC with a patient-level interval. Writes probe.npz and checkpoint1.json."""
    rows, patients, y, parts = load_table_and_split()
    RUNS.mkdir(parents=True, exist_ok=True)
    cache = RUNS / "features.npy"
    if cache.exists() and len(np.load(cache)) == len(rows):
        x = np.load(cache)
    else:
        model, unused = usfm.load_backbone()
        print(f"USFM loaded; checkpoint keys the model does not use: {unused}", flush=True)
        x = np.concatenate([usfm.features(model, np.stack([usfm.prepare(DATA / "Images" / (r["id"] + ".png")) for r in rows[i:i + 64]]))
                            for i in range(0, len(rows), 64)])
        np.save(cache, x)
    p = probe(x, y, parts)
    np.savez(RUNS / "probe.npz", w=p["w"], b=p["b"], threshold=p["threshold"])
    out = {}
    for name, k in (("train", 0), ("validation", 1), ("test", 2)):
        s = x[parts == k] @ p["w"] + p["b"]
        t = parts == k
        out[name] = {"patients": len(set(patients[t])), "images": int(t.sum()), "malignant": int(y[t].sum()),
                     "sensitivity": float((s[y[t]] >= p["threshold"]).mean()), "specificity": float((s[~y[t]] < p["threshold"]).mean()),
                     "auc": auc(y[t], s) if name != "test" else bootstrap_auc(y[t], s, patients[t])}
    out["penalty"], out["threshold"], out["seed"] = p["penalty"], p["threshold"], SEED
    (RUNS / "checkpoint1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def u8(a) -> str:
    return classify.u8(a)


def probe_tag(path) -> str:
    """Short hash of the trained linear layer: cached explanations belong to one classifier, so a retrain starts a new cache."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:10]


def explain_test_images(limit: int | None = None) -> None:
    """Explain every test image, score the maps against the tumour outline, write ultrasound_data.js and ultrasound/*.js."""
    import torch

    rows, patients, y, parts = load_table_and_split()
    saved = np.load(RUNS / "probe.npz")
    done = json.loads((RUNS / "checkpoint1.json").read_text())
    if not np.isclose(float(saved["threshold"]), done["threshold"]):
        raise SystemExit("probe.npz and checkpoint1.json disagree: rerun ultrasound.py")
    device = os.environ.get("XAI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    backbone, _ = usfm.load_backbone()
    net = make_net(backbone, saved["w"], float(saved["b"]), float(saved["threshold"])).to(device)
    print(f"device: {device}", flush=True)
    broken = randomise(net)
    prior = usual_map(load_mask(mask_path(t["id"])) for t, k in zip(rows, parts) if k == 0)
    test = [r for r, k in zip(rows, parts) if k == 2]
    order = np.random.default_rng(SEED).permutation(len(test))
    shown = {test[i]["id"] for c in CLASSES for i in [j for j in order if test[j]["malignant"] == (c == "Malignant")][:PER_CLASS]}
    cache, out = RUNS / "explain" / probe_tag(RUNS / "probe.npz"), HERE / "ultrasound"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    records = []
    for n, r in enumerate(test[:limit]):
        c = cache / f"{r['id']}.json"
        finding = CLASSES[0] if r["malignant"] else CLASSES[1]
        page = out / f"{finding}_{r['id']}.js"
        if c.exists() and (page.exists() or r["id"] not in shown):
            records.append(json.loads(c.read_text()))
            continue
        x = load_gray(DATA / "Images" / (r["id"] + ".png")).to(device)
        mask = load_mask(mask_path(r["id"]))
        with torch.no_grad():
            p = float(torch.sigmoid(net(x))[0, 0])
        res = evaluate(net, x, mask, prior, seed=n, broken=broken if r["id"] in shown else None)
        rec = {"image": r["id"] + ".png", "finding": finding, "patient": r["patient"], "score": p, "detected": (p >= 0.5) == r["malignant"],
               "box": [box_of(mask)], "scores": res["scores"]}
        if r["id"] in shown:
            volumes = {"ct": u8(x[0, 0].cpu().numpy() * 255), "maps": {k: u8(v * 255) for k, v in res["maps"].items()}}
            page.write_text(f"(window.XRAY_CASES=window.XRAY_CASES||{{}})[{json.dumps(page.stem)}]={json.dumps(volumes)};", encoding="utf-8")
        c.write_text(json.dumps(rec))
        records.append(rec)
        print(f"{n + 1}/{len(test)} {r['id']} score {p:.2f} {'ok' if rec['detected'] else 'wrong'}", flush=True)
    if limit:
        return
    methods = METHODS + [REFERENCE]
    data = {
        "model": "USFM ViT-B (frozen) + linear layer", "methods": [list(m) for m in methods], "metrics": METRICS, "findings": list(CLASSES),
        "classifier": {k: done[k] for k in ("test", "threshold", "penalty")},
        "stats": {key: {"targets": len(rs), "patients": len({r["patient"] for r in rs}), "detected": sum(r["detected"] for r in rs),
                        "all": classify.summary(rs, methods, METRICS),
                        "found": classify.summary([r for r in rs if r["detected"]], methods, METRICS) if any(r["detected"] for r in rs) else None}
                  for key, rs in [("all", records)] + [(f, [r for r in records if r["finding"] == f]) for f in CLASSES]},
        "images": {f: [{k: r[k] for k in ("image", "score", "detected", "box", "scores")}
                       for r in records if r["finding"] == f and r["image"][:-4] in shown] for f in CLASSES},
    }
    (HERE / "ultrasound_data.js").write_text("window.XRAY=" + json.dumps(data) + ";", encoding="utf-8")
    print("wrote ultrasound_data.js")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", action="store_true", help="after checkpoint 1: explain the test images")
    ap.add_argument("--limit", type=int, help="only the first N test images (smoke run; writes no page data)")
    args = ap.parse_args()
    explain_test_images(args.limit) if args.explain else train_probe()


if __name__ == "__main__":
    main()
