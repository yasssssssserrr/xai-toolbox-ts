"""Explain a chest X-ray classifier and score the explanations against NIH finding boxes.

Model: TorchXRayVision densenet121-res224-pc (trained on PadChest, so the NIH test images are new to it).
Writes xray_data.js and xray/<finding>_<image>.js for xray.html; per-image scores are cached in runs/xray/ so an
interrupted run continues. Research only, not for medical use.

usage: <xai-totalsegmentator venv python> classify.py [--limit N]
"""
import argparse
import base64
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

import analysis

HERE = Path(__file__).parent
DATA, RUNS, OUT = HERE / "data" / "xray", HERE / "runs" / "xray", HERE / "xray"
SIZE, PER_FINDING = 224, 10
WEIGHTS = "densenet121-res224-pc"
BLUR_PX, BACKGROUNDS, IG_STEPS, SEGMENTS, SAMPLES, WINDOW, STRIDE = 10, 16, 32, 64, 500, 32, 16
FRACTIONS = np.linspace(0, 1, 11)
FINER_LABELS, FINER_ALPHA = 3, 1.0  # the defaults of the official integration (pytorch-grad-cam)

METHODS = [
    ("gradcam", "Grad-CAM", "Reads the last layer of the network, so the map is coarse (7 x 7 squares, enlarged)."),
    ("finer_cam", "Finer-CAM", f"Like Grad-CAM, but marks what separates this finding from the {FINER_LABELS} findings the model scores most like it."),
    ("integrated_gradients", "Integrated Gradients", f"Turns a blurred X-ray into the real one in {IG_STEPS} steps and adds up how each point changes the score."),
    ("occlusion", "Occlusion", f"Blurs one {WINDOW} px square at a time and measures how much the score drops."),
    ("lime", "LIME", f"Cuts the X-ray into about {SEGMENTS} regions, hides random sets of them {SAMPLES} times and estimates which ones matter."),
    ("kernel_shap", "KernelSHAP", f"Also hides regions, and shares the score out between them with Shapley values, a rule for fair credit."),
    ("deep_shap", "Deep SHAP", f"Compares this X-ray with {BACKGROUNDS} others inside the network and gives each point its share of the difference."),
]
REFERENCE = ("prior", "Where boxes usually are (reference)",
             "Where boxes of this finding usually are in other patients. It never looks at the image.")
METRICS = [("inside", "Share of attribution inside the box", "higher"), ("pointing", "Pointing game hit rate", "higher"),
           ("deletion", "Deletion", "lower"), ("insertion", "Insertion", "higher"), ("road", "ROAD gap", "higher"),
           ("randomised", "|Spearman| after weight randomisation, closer to 0", "lower")]


# ---- geometry and statistics (no model needed)
def box_mask(box, width: int, height: int, size: int = SIZE) -> np.ndarray:
    x, y, w, h = box
    sx, sy = size / width, size / height
    x0, y0 = min(int(x * sx), size - 1), min(int(y * sy), size - 1)
    m = np.zeros((size, size), bool)
    m[y0:max(y0 + 1, int(round((y + h) * sy))), x0:max(x0 + 1, int(round((x + w) * sx)))] = True
    return m


def prior_map(rows: list[dict], finding: str, patient: str) -> np.ndarray:
    """Share of other patients' boxes of this finding that cover each pixel (all NIH images are 1024 px)."""
    masks = [box_mask(r["box"], 1024, 1024) for r in rows if r["finding"] == finding and r["patient"] != patient]
    return np.mean(masks, axis=0) if masks else np.zeros((SIZE, SIZE))


def inside_box(amap: np.ndarray, mask: np.ndarray) -> float:
    total = float(amap.sum())
    return float(amap[mask].sum()) / total if total > 0 else 0.0


def pointing_hit(amap: np.ndarray, mask: np.ndarray) -> bool:
    """Is the maximum inside the box? Superpixel maps tie on a region: then most of that region must be."""
    return bool(amap.max() > 0 and mask[amap == amap.max()].mean() >= 0.5)


def by_patient(pairs) -> dict:
    """[(patient, value)] -> t interval over per-patient means."""
    groups: dict = {}
    for patient, v in pairs:
        groups.setdefault(patient, []).append(v)
    return analysis.t_ci(float(np.mean(v)) for v in groups.values())


def positive(a: np.ndarray) -> np.ndarray:
    """Evidence for the finding, scaled to 0..1."""
    a = np.clip(a, 0, None)
    hi = np.percentile(a, 99.5) or a.max()
    return np.clip(a / hi, 0, 1) if hi > 0 else a


def operating_score(p: float, thresh: float) -> float:
    """Probability rescaled so that the model's own threshold for this label sits at 0.5."""
    return p / (thresh * 2) if p < thresh else 1 - (1 - p) / ((1 - thresh) * 2)


# ---- model
def relu_max_pool():
    """3x3, stride 2 max pooling written as max(a, b) = a + relu(b - a), for non-negative inputs.

    Same output as MaxPool2d(3, 2, 1), but DeepLift's ReLU rule keeps the attributions complete; Captum's
    max-pool rule does not when windows overlap.
    """
    import torch
    from torch import nn

    class ReluMaxPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps = nn.ModuleList(nn.ReLU() for _ in range(8))  # DeepLift forbids reusing a module

        def forward(self, x):
            n, c, h, w = x.shape
            v = nn.functional.unfold(x, 3, padding=1, stride=2).view(n, c, 9, (h + 1) // 2, (w + 1) // 2)
            out = v[:, :, 0]
            for i, relu in enumerate(self.steps, 1):
                out = out + relu(v[:, :, i] - out)
            return out

    return ReluMaxPool()


def load_model():
    """(logit network with out-of-place ReLUs, finding names, operating thresholds)."""
    sys.path.insert(0, str(HERE / "vendor"))
    import torch
    import torchxrayvision as xrv
    from torch import nn

    m = xrv.models.DenseNet(weights=WEIGHTS)
    for mod in m.features.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False  # DeepLift hooks need the inputs
    m.features.pool0 = relu_max_pool()
    net = nn.Sequential(m.features, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), m.classifier)
    return net.eval().to("cuda" if torch.cuda.is_available() else "cpu"), list(m.pathologies), np.asarray(m.op_threshs)


def load_image(path: Path):
    """(1,1,224,224) tensor in the model's [-1024, 1024] range, and the original width and height."""
    import torch
    from PIL import Image

    a = np.asarray(Image.open(path), np.float32)
    a = a[..., 0] if a.ndim == 3 else a  # some NIH PNGs are RGBA
    t = torch.from_numpy((2 * a / 255 - 1) * 1024)[None, None]
    t = torch.nn.functional.interpolate(t, (SIZE, SIZE), mode="bilinear", antialias=True)
    return t, a.shape[1], a.shape[0]


def blur(x):
    import torch

    return torch.from_numpy(gaussian_filter(x[0, 0].cpu().numpy(), BLUR_PX))[None, None].to(x.device)


def superpixels(x):
    import torch
    from skimage.segmentation import slic

    a = (x[0, 0].cpu().numpy() + 1024) / 2048
    seg = slic(a, n_segments=SEGMENTS, compactness=0.1, channel_axis=None, start_label=0)
    return torch.from_numpy(seg.astype(np.int64))[None, None].to(x.device)


def finer_neighbours(logits, target: int, comparable: list[int]) -> list[int]:
    """The FINER_LABELS comparable labels whose logits are closest to the target's, never the target itself."""
    others = [k for k in comparable if k != target]
    return [others[i] for i in (logits[others] - logits[target]).abs().argsort()[:FINER_LABELS].tolist()]


def finer_score(logits, target: int, comparable: list[int], alpha: float = FINER_ALPHA):
    """(B,1) what Finer-CAM explains: the target logit minus its closest labels (Zhang et al., CVPR 2025).

    Adapted to a multi-label model: the closest labels are weighted by their sigmoid, not by a softmax. Batch of one.
    """
    import torch

    z = logits[:, finer_neighbours(logits[0].detach(), target, comparable)]
    w = torch.sigmoid(z)
    return logits[:, [target]] - alpha * (w * z).sum(1, keepdim=True) / w.sum(1, keepdim=True)


def explain(net, x, target: int, backgrounds, comparable: list[int], seed: int = 0, only=None) -> dict[str, np.ndarray]:
    """Signed attribution per method for the raw logit `target`; Deep SHAP also returns its completeness error."""
    import torch
    from captum import attr
    from captum._utils.models.linear_model import SkLearnLasso

    torch.manual_seed(seed)
    base, seg = blur(x), superpixels(x)
    n = int(seg.max()) + 1
    run = {
        "gradcam": lambda: attr.LayerAttribution.interpolate(
            attr.LayerGradCam(net, net[0]).attribute(x, target=target, relu_attributions=True), (SIZE, SIZE), "bilinear"),
        "finer_cam": lambda: attr.LayerAttribution.interpolate(
            attr.LayerGradCam(lambda i: finer_score(net(i), target, comparable), net[0]).attribute(
                x, target=0, relu_attributions=True), (SIZE, SIZE), "bilinear"),
        "integrated_gradients": lambda: attr.IntegratedGradients(net).attribute(
            x, baselines=base, target=target, n_steps=IG_STEPS, internal_batch_size=16),
        "occlusion": lambda: attr.Occlusion(net).attribute(
            x, (1, WINDOW, WINDOW), strides=(1, STRIDE, STRIDE), baselines=base, target=target, perturbations_per_eval=64),
        # Captum's default Lasso penalty (1.0) zeroes every coefficient at logit scale
        "lime": lambda: attr.Lime(net, interpretable_model=SkLearnLasso(alpha=0.01)).attribute(
            x, baselines=base, target=target, feature_mask=seg, n_samples=SAMPLES, perturbations_per_eval=64,
            return_input_shape=True),
        "kernel_shap": lambda: attr.KernelShap(net).attribute(
            x, baselines=base, target=target, feature_mask=seg, n_samples=max(SAMPLES, 2 * n), perturbations_per_eval=64,
            return_input_shape=True),
        "deep_shap": lambda: attr.DeepLiftShap(net).attribute(x, baselines=backgrounds, target=target),
    }
    out = {}
    for name, f in run.items():
        if only and name not in only:
            continue
        out[name] = f().detach()[0, 0].cpu().numpy()
    return out


def label_relevance(net, x, names: list[str], threshs, backgrounds) -> list[dict]:
    """Score and total Deep SHAP relevance of every label the model has, for one image.

    The total is the sum of the attribution map: positive pushes the label up compared with the background X-rays.
    """
    import torch
    from captum import attr

    with torch.no_grad():
        probs = torch.sigmoid(net(x))[0].tolist()
    explainer = attr.DeepLiftShap(net)
    return [{"label": name.replace("_", " "), "score": operating_score(probs[k], float(threshs[k])),
             "relevance": float(explainer.attribute(x, baselines=backgrounds, target=k).sum())}
            for k, name in enumerate(names) if name and np.isfinite(threshs[k])]


def completeness_error(net, x, target: int, backgrounds, amap: np.ndarray) -> float:
    """|sum of attributions - (f(x) - mean f(backgrounds))| relative to that difference."""
    import torch

    with torch.no_grad():
        delta = float(net(x)[0, target] - net(backgrounds)[:, target].mean())
    return abs(float(amap.sum()) - delta) / max(abs(delta), 1e-6)


def impute2d(x, known, noise_sd: float, seed: int, iters: int = 200):
    """Noisy linear imputation (ROAD) for a batch of masks: x (1,1,H,W), known (B,1,H,W) of 0/1."""
    import torch
    import torch.nn.functional as F

    num, den = x * known, known.clone()
    for _ in range(2):  # box-blurred kept pixels as the first guess
        num, den = (F.avg_pool2d(a, 9, 1, 4, count_include_pad=False) for a in (num, den))
    mean = (x * known).sum((2, 3), keepdim=True) / known.sum((2, 3), keepdim=True).clamp_min(1)
    v = torch.where(den > 1e-4, num / den.clamp_min(1e-4), mean)
    v = known * x + (1 - known) * v
    w = torch.tensor([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], device=x.device)[None, None]
    for _ in range(iters):
        v = known * x + (1 - known) * F.conv2d(F.pad(v, (1,) * 4, mode="replicate"), w)
    g = torch.Generator(x.device).manual_seed(seed)
    return v + (1 - known) * noise_sd * torch.randn(v.shape, generator=g, device=x.device)


def faithfulness(net, x, amap: np.ndarray, target: int, thresh: float, seed: int) -> dict:
    """Deletion, insertion (blur fill) and ROAD gap on the operating-point score (0.5 = threshold)."""
    import torch

    order = np.lexsort((np.random.default_rng(seed).random(amap.size), -amap.ravel()))  # ties in random order
    rank = torch.from_numpy(np.argsort(order).reshape(amap.shape)).to(x.device)[None, None]

    def score(batch):
        with torch.no_grad():
            p = torch.sigmoid(net(batch)[:, target])
        return torch.where(p < thresh, p / (thresh * 2), 1 - (1 - p) / ((1 - thresh) * 2)).cpu().numpy()

    top = torch.cat([rank < f * amap.size for f in FRACTIONS]).float()  # 1 = among the f most relevant
    fill = blur(x)
    deletion = score(x * (1 - top) + fill * top)
    insertion = score(x * top + fill * (1 - top))
    inner = FRACTIONS[1:-1]
    remove = torch.cat([rank < f * amap.size for f in inner]).float()              # most relevant first
    remove_least = torch.cat([rank >= (1 - f) * amap.size for f in inner]).float()  # least relevant first
    noise_sd = float((x - torch.nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)).std())
    road = score(impute2d(x, 1 - torch.cat([remove, remove_least]), noise_sd, seed))
    return {"deletion": float(deletion[1:-1].mean()), "insertion": float(insertion[1:-1].mean()),
            "road": float(road[len(inner):].mean() - road[:len(inner)].mean())}


# ---- run
def u8(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a, np.uint8).tobytes()).decode()


def summary(records: list[dict], methods=None, metrics=None) -> dict:
    """{metric: {method: interval over patients, plus the difference to the reference map}}."""
    out = {}
    methods, metrics = methods or METHODS + [REFERENCE], metrics or METRICS
    for metric, _, _ in metrics:
        rows = {}
        base = {(r["image"], r["finding"]): r["scores"]["prior"].get(metric) for r in records}
        for mid, _, _ in methods:
            have = [(r["patient"], r["scores"][mid][metric], base[(r["image"], r["finding"])])
                    for r in records if r["scores"].get(mid, {}).get(metric) is not None]
            if not have:
                continue
            rows[mid] = by_patient((p, float(v)) for p, v, _ in have)
            if mid != "prior" and all(b is not None for _, _, b in have):
                rows[mid]["vs"] = by_patient((p, float(v) - float(b)) for p, v, b in have)
        out[metric] = rows
    return out


def main() -> None:
    import torch

    import fetch_xrays

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N boxes (smoke run; writes no page data)")
    args = ap.parse_args()

    rows = fetch_xrays.read_boxes(DATA / "BBox_List_2017.csv")
    boxes: dict = {}  # an image can have several boxes of one finding: they are one target
    for r in rows:
        boxes.setdefault((r["finding"], r["image"]), []).append(r)
    keys = sorted(boxes)
    shown = {k for f in {f for f, _ in keys} for k in [k for k in keys if k[0] == f][:PER_FINDING]}
    net, names, threshs = load_model()
    device = next(net.parameters()).device
    broken = copy.deepcopy(net)
    torch.manual_seed(0)
    for mod in broken.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()

    comparable = [k for k, name in enumerate(names) if name and np.isfinite(threshs[k])]  # the other outputs are dummies
    images = sorted({i for _, i in keys})
    pick = np.random.default_rng(0).permutation(len(images))
    pool = [images[i] for i in pick[:BACKGROUNDS * 2]]  # twice as many, so the own patient can be left out
    pool_x = {i: load_image(DATA / i)[0] for i in pool}

    RUNS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    records = []
    for n, (finding, image) in enumerate(keys[:args.limit]):
        cache = RUNS / f"{finding}_{image[:-4]}.json"
        page = OUT / f"{finding}_{image[:-4]}.js"
        if cache.exists() and (page.exists() or (finding, image) not in shown):
            records.append(json.loads(cache.read_text()))
            continue
        group = boxes[(finding, image)]
        patient = group[0]["patient"]
        x, width, height = load_image(DATA / image)
        x = x.to(device)
        mask = np.any([box_mask(r["box"], width, height) for r in group], axis=0)
        target = names.index(finding)
        backgrounds = torch.cat([v for i, v in pool_x.items() if i.split("_")[0] != patient][:BACKGROUNDS]).to(device)
        maps = explain(net, x, target, backgrounds, comparable, seed=n)
        error = completeness_error(net, x, target, backgrounds, maps["deep_shap"])
        maps = {k: positive(v) for k, v in maps.items()}
        maps["prior"] = prior_map(rows, finding, patient)
        with torch.no_grad():
            p = float(torch.sigmoid(net(x)[0, target]))
        t = float(threshs[target])
        rec = {"finding": finding, "image": image, "patient": patient, "completeness_error": error,
               "score": operating_score(p, t), "detected": p >= t,
               "box": [[round(v * SIZE / (width if i % 2 == 0 else height), 1) for i, v in enumerate(r["box"])] for r in group],
               "scores": {k: {"inside": inside_box(v, mask), "pointing": pointing_hit(v, mask),
                              **faithfulness(net, x, v, target, t, seed=n)} for k, v in maps.items()}}
        if (finding, image) in shown:
            after = explain(broken, x, target, backgrounds, comparable, seed=n)
            for k, v in after.items():
                a, b = maps[k].ravel(), positive(v).ravel()
                rho = spearmanr(a, b).statistic if a.std() > 0 and b.std() > 0 else 0.0
                rec["scores"][k]["randomised"] = abs(float(rho))
            ct = (x[0, 0].cpu().numpy() + 1024) / 2048 * 255
            volumes = {"ct": u8(ct), "maps": {k: u8(v * 255) for k, v in maps.items()}}
            page.write_text(f"(window.XRAY_CASES=window.XRAY_CASES||{{}})[{json.dumps(page.stem)}]={json.dumps(volumes)};",
                            encoding="utf-8")
        cache.write_text(json.dumps(rec))
        records.append(rec)
        if n % 20 == 0:
            print(f"{n + 1}/{len(keys)} {finding} {image} completeness error {error:.3f}", flush=True)

    for n, r in enumerate(records):  # methods added after a record was cached: compute only those
        missing = [m for m, _, _ in METHODS if m not in r["scores"]]
        if not missing:
            continue
        finding, image = r["finding"], r["image"]
        group = boxes[(finding, image)]
        x, width, height = load_image(DATA / image)
        x = x.to(device)
        mask = np.any([box_mask(b["box"], width, height) for b in group], axis=0)
        target, t = names.index(finding), float(threshs[names.index(finding)])
        backgrounds = torch.cat([v for i, v in pool_x.items() if i.split("_")[0] != r["patient"]][:BACKGROUNDS]).to(device)
        maps = {k: positive(v) for k, v in explain(net, x, target, backgrounds, comparable, seed=n, only=missing).items()}
        for k, v in maps.items():
            r["scores"][k] = {"inside": inside_box(v, mask), "pointing": pointing_hit(v, mask),
                              **faithfulness(net, x, v, target, t, seed=n)}
        if (finding, image) in shown:
            for k, v in explain(broken, x, target, backgrounds, comparable, seed=n, only=missing).items():
                a, b = maps[k].ravel(), positive(v).ravel()
                rho = spearmanr(a, b).statistic if a.std() > 0 and b.std() > 0 else 0.0
                r["scores"][k]["randomised"] = abs(float(rho))
            page = OUT / f"{finding}_{image[:-4]}.js"
            head, body = page.read_text("utf-8").split("]=", 1)
            volumes = json.loads(body[:-1])
            volumes["maps"].update({k: u8(v * 255) for k, v in maps.items()})
            page.write_text(f"{head}]={json.dumps(volumes)};", encoding="utf-8")
        (RUNS / f"{finding}_{image[:-4]}.json").write_text(json.dumps(r))
        if n % 100 == 0:
            print(f"added {', '.join(missing)}: {n + 1}/{len(records)}", flush=True)

    for r in records:  # every label of the model, for the images the page shows; also fills older cache files
        if (r["finding"], r["image"]) not in shown or "labels" in r:
            continue
        x = load_image(DATA / r["image"])[0].to(device)
        backgrounds = torch.cat([v for i, v in pool_x.items() if i.split("_")[0] != r["patient"]][:BACKGROUNDS]).to(device)
        r["labels"] = label_relevance(net, x, names, threshs, backgrounds)
        (RUNS / f"{r['finding']}_{r['image'][:-4]}.json").write_text(json.dumps(r))

    worst = max(r["completeness_error"] for r in records)
    print(f"{len(records)} targets; Deep SHAP completeness error median "
          f"{np.median([r['completeness_error'] for r in records]):.3f}, worst {worst:.3f}")
    if args.limit:
        return
    findings = sorted({r["finding"] for r in records})
    data = {
        "model": WEIGHTS, "methods": [list(m) for m in METHODS + [REFERENCE]], "metrics": METRICS, "findings": findings,
        "completeness_median": float(np.median([r["completeness_error"] for r in records])),
        "stats": {key: {"targets": len(rs), "patients": len({r["patient"] for r in rs}),
                        "detected": sum(r["detected"] for r in rs), "all": summary(rs),
                        "found": summary([r for r in rs if r["detected"]]) if any(r["detected"] for r in rs) else None}
                  for key, rs in [("all", records)] + [(f, [r for r in records if r["finding"] == f]) for f in findings]},
        "images": {f: [{k: r[k] for k in ("image", "score", "detected", "box", "scores", "labels")}
                       for r in records if r["finding"] == f and (f, r["image"]) in shown] for f in findings},
    }
    (HERE / "xray_data.js").write_text("window.XRAY=" + json.dumps(data) + ";", encoding="utf-8")
    print("wrote xray_data.js")


if __name__ == "__main__":
    main()
