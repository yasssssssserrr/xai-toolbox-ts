"""Render the static viewer's images and data: one axial slice per case and organ (CT, masks, each
attribution map, the cascading-randomisation strip) plus site/data.json with curves and summary."""
import json
from pathlib import Path

import numpy as np
from matplotlib import colors
from matplotlib import pyplot as plt
from scipy.ndimage import binary_erosion, zoom

RUNS, SITE = Path("runs"), Path("site")
HU_MEAN, HU_STD = -50.38697721419439, 503.39235619144  # plans.json foreground intensity properties (z-scoring)
WINDOW = (40 - 200, 40 + 200)  # soft-tissue window, level 40 / width 400 HU
UPSCALE = 1  # native 3 mm pixels; the browser scales them up (keeps the repo small)
HEAT = colors.to_rgb("#f47230")  # one hue; opacity encodes attribution magnitude
GT_RGB, PRED_RGB = colors.to_rgb("#00b894"), colors.to_rgb("#257de0")
METHODS = ["gradcam_decoder", "gradcam_bottleneck", "integrated_gradients", "occlusion"]
CASCADE_SHOW = ["seg_layers", "decoder.1", "encoder.4", "encoder.0"]


def display(a: np.ndarray) -> np.ndarray:
    """Axial plane (Y, X) of a RAS-ordered volume to radiological view: anterior up, patient right on the left."""
    return zoom(np.flip(a, axis=(0, 1)), UPSCALE, order=1)


def ct_rgb(x: np.ndarray) -> np.ndarray:
    hu = x.astype(np.float32) * HU_STD + HU_MEAN
    g = np.clip((hu - WINDOW[0]) / (WINDOW[1] - WINDOW[0]), 0, 1)
    return np.repeat(display(g)[..., None], 3, axis=2)


def overlay(base: np.ndarray, attr: np.ndarray, vmax: float) -> np.ndarray:
    a = np.clip(display(np.maximum(attr.astype(np.float32), 0)) / vmax, 0, 1)[..., None] * 0.85
    return base * (1 - a) + np.array(HEAT) * a


def contour(img: np.ndarray, mask: np.ndarray, rgb: tuple) -> np.ndarray:
    m = display(mask.astype(np.float32)) > 0.5
    edge = m & ~binary_erosion(m)
    out = img.copy()
    out[edge] = rgb
    return out


def save(path: Path, img: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(img, 0, 1))
    return str(path.relative_to(SITE)).replace("\\", "/")


def render(run: Path) -> dict:
    r = json.loads((run / "results.json").read_text())
    z = np.load(run / "maps.npz")
    mask = z["mask"]
    k = int(round(np.argwhere(mask)[:, 0].mean()))  # axis 0 is superior-inferior; slice through the organ centre
    s = {key: z[key][k] for key in z.files}
    base = ct_rgb(s["x"])
    d = SITE / "img" / run.name
    imgs = {"ct": save(d / "ct.png", base),
            "masks": save(d / "masks.png", contour(contour(base, s["gt"], GT_RGB), s["mask"], PRED_RGB))}
    for m in METHODS:
        vol = z[m].astype(np.float32)
        vmax = float(np.percentile(vol[vol > 0], 99.5)) if (vol > 0).any() else 1.0  # per-volume scale
        imgs[m] = save(d / f"{m}.png", overlay(base, s[m], vmax))
    cascade = {}
    for m in ("gradcam_decoder", "integrated_gradients"):
        row = []
        for stage in ["original", *CASCADE_SHOW]:
            key = m if stage == "original" else f"cascade/{stage}/{m}"
            vol = z[key].astype(np.float32)
            vmax = float(np.percentile(vol[vol > 0], 99.5)) if (vol > 0).any() else 1.0
            row.append({"stage": stage, "img": save(d / f"cascade_{m}_{stage}.png", overlay(base, s[key], vmax))})
        cascade[m] = row
    return {"id": run.name, "case": r["case"], "organ": r["organ"], "slice": k, "dice_pred_vs_gt": r["dice_pred_vs_gt"],
            "images": imgs, "cascade": cascade, "fractions": r["fractions"],
            "curves": {key: {mode: [p for p, _ in v[mode]] for mode in v} for key, v in r["curves"].items()},
            "cascade_scores": r["cascade"], "context": r["context"]}


def main() -> None:
    cases = [render(p.parent) for p in sorted(RUNS.glob("*/results.json"))]
    summary = json.loads(Path("results/summary.json").read_text())
    (SITE / "data.json").write_text(json.dumps({"cases": cases, "summary": summary}))
    print(f"rendered {len(cases)} case/organ pairs into {SITE}")


if __name__ == "__main__":
    main()
