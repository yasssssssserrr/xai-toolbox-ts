"""Recompute one case/organ on the CPU and compare with the GPU run: attribution maps (Spearman, relative
max difference), IG completeness and context Dice. Writes results/cpu_vs_gpu.json."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from xai_ts import context as ctx
from xai_ts.attribution import OrganScore, grad_cam, integrated_gradients
from xai_ts.metrics import dice, rank_corr
from xai_ts.model import load_predictor

import run_case as rc  # same constants as the main run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="e.g. runs/s0013_liver")
    a = ap.parse_args()
    gpu = json.loads((a.run / "results.json").read_text())
    z = np.load(a.run / "maps.npz")
    x, mask, gt, labels = z["x"], z["mask"], z["gt"], z["labels"]
    p = load_predictor("cpu")
    net, c = p.network, gpu["class_id"]
    score = OrganScore(net, c, mask)
    xt = torch.from_numpy(x)[None, None]
    base = torch.from_numpy(gaussian_filter(x, rc.IG_BASELINE_BLUR_VOX).astype(np.float32))[None, None]
    cpu_maps = {k: grad_cam(score, dict(net.named_modules())[layer], xt) for k, layer in rc.GRADCAM_LAYERS.items()}
    cpu_maps["integrated_gradients"], ig_err = integrated_gradients(score, xt, base, rc.IG_STEPS)
    out = {"run": a.run.name, "gpu_device": gpu["device"], "maps": {}, "ig_completeness_error": {"gpu": gpu["ig_completeness_error"], "cpu": ig_err}}
    for k, m in cpu_maps.items():
        g = z[k].astype(np.float32)
        out["maps"][k] = {"spearman": rank_corr(g, m), "max_abs_diff_rel": float(np.abs(g - m).max() / np.abs(g).max())}
    hu_std = p.plans_manager.foreground_intensity_properties_per_channel["0"]["std"]
    perturbed = {"none": x, "keep_30mm_around_organ": ctx.keep_margin(x, mask, 10), "noise_100HU": ctx.add_noise(x, 100, hu_std, rc.SEED),
                 "resolution_x3": ctx.lower_resolution(x, 3), "remove_other_structures": ctx.remove_labels(x, (labels > 0) & ~mask)}
    out["context_dice_vs_gt"] = {}
    for k, xp in perturbed.items():
        with torch.no_grad():
            pred = net(torch.from_numpy(xp)[None, None])[0].argmax(0).numpy() == c
        out["context_dice_vs_gt"][k] = {"gpu": gpu["context"][k]["dice_vs_gt"], "cpu": dice(pred, gt)}
    Path("results").mkdir(exist_ok=True)
    Path("results/cpu_vs_gpu.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
