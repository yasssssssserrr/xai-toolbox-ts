"""Run every experiment for one case and one organ; writes runs/<case>_<organ>/{maps.npz,results.json}.
Resumable: an existing results.json is skipped. All randomness is seeded (SEED)."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from xai_ts import context as ctx
from xai_ts.attribution import OrganScore, grad_cam, integrated_gradients, occlusion
from xai_ts.metrics import dice, importance_order, perturbation_curve, rank_corr, ssim
from xai_ts.model import CLASS_IDS, default_device, load_predictor, preprocess
from xai_ts.sanity import CASCADE, randomise_
from xai_ts.volume import crop, patch_around

SEED = 0
FRACTIONS = np.array([0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
IG_STEPS, IG_STEPS_SANITY = 32, 8
IG_BASELINE_BLUR_VOX = 5  # Gaussian sigma, 15 mm
OCC_BLOCK = 16  # voxels = 48 mm at 3 mm spacing; box = organ bbox + half a block
N_RANDOM_ORDERS = 5
GRADCAM_LAYERS = {"gradcam_decoder": "decoder.stages.1", "gradcam_bottleneck": "encoder.stages.4"}
N_CLASSES = 118
DEVICE = default_device()


def module(net: torch.nn.Module, name: str) -> torch.nn.Module:
    return dict(net.named_modules())[name]


def predict(net: torch.nn.Module, x: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return net(torch.from_numpy(x)[None].to(DEVICE))[0].cpu()


def explain(score: OrganScore, xt: torch.Tensor, base: torch.Tensor, ig_steps: int) -> dict[str, np.ndarray]:
    maps = {k: grad_cam(score, module(score.net, layer), xt) for k, layer in GRADCAM_LAYERS.items()}
    maps["integrated_gradients"], _ = integrated_gradients(score, xt, base, ig_steps)
    return maps


def run(p, case: Path, organ: str, x_full: np.ndarray, gt_full: np.ndarray, out: Path) -> None:
    t0, timing = time.time(), {}
    c, net, hu_std = CLASS_IDS[organ], p.network, p.plans_manager.foreground_intensity_properties_per_channel["0"]["std"]
    if not (gt_full == c).any():
        print(f"{case.name} {organ}: organ absent in the reference, skipped", flush=True)
        return
    sl = patch_around(gt_full.shape, np.argwhere(gt_full == c).mean(0), tuple(p.configuration_manager.patch_size))
    x, gt = crop(x_full, sl)[0], crop(gt_full, sl) == c
    labels = predict(net, x[None]).argmax(0).numpy()
    mask = labels == c
    if not mask.any():
        print(f"{case.name} {organ}: organ not predicted in the patch, skipped", flush=True)
        return
    score = OrganScore(net, c, mask)
    xt = torch.from_numpy(x)[None, None].to(DEVICE)
    base = torch.from_numpy(gaussian_filter(x, IG_BASELINE_BLUR_VOX).astype(np.float32))[None, None].to(DEVICE)

    def seg_metrics(xp: np.ndarray) -> tuple[float, float]:
        logits = predict(net, xp[None])
        prob = torch.softmax(logits, 0)[c][torch.from_numpy(mask)].mean().item()
        return prob, dice(logits.argmax(0).numpy() == c, mask)

    res = {"case": case.name, "organ": organ, "class_id": c, "patch_slices": [[s.start, s.stop] for s in sl],
           "mask_voxels": int(mask.sum()), "dice_pred_vs_gt": dice(mask, gt), "seed": SEED,
           "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
           "torch": torch.__version__, "cuda": torch.version.cuda}

    # 0. why a zero IG baseline fails here: the target score is ~invariant to input scaling
    with torch.no_grad():
        res["score_vs_input_scale"] = {str(a): score(a * xt).item() for a in (0.0, 0.01, 0.1, 0.5, 1.0)}

    # 1. attributions
    t = time.time()
    maps = {k: grad_cam(score, module(net, layer), xt) for k, layer in GRADCAM_LAYERS.items()}
    maps["integrated_gradients"], res["ig_completeness_error"] = integrated_gradients(score, xt, base, IG_STEPS)
    # IG = (x - baseline) * mean path gradient; how much of its ranking the input term alone explains:
    res["ig_vs_input_term_spearman"] = rank_corr(maps["integrated_gradients"], x - base.cpu().numpy()[0, 0])
    zz, yy, xx = np.nonzero(mask)
    box = tuple(slice(max(0, lo - OCC_BLOCK // 2), min(n, hi + 1 + OCC_BLOCK // 2))
                for lo, hi, n in zip((zz.min(), yy.min(), xx.min()), (zz.max(), yy.max(), xx.max()), x.shape))
    maps["occlusion"] = occlusion(score, xt, box, OCC_BLOCK, ctx.FILL)
    timing["attributions"] = time.time() - t

    # 2. faithfulness: deletion / insertion vs random orderings
    t = time.time()
    rng = np.random.default_rng(SEED)
    orders = {k: importance_order(v, rng) for k, v in maps.items()}
    orders |= {f"random_{i}": rng.permutation(x.size) for i in range(N_RANDOM_ORDERS)}
    res["fractions"] = FRACTIONS.tolist()
    res["curves"] = {k: {m: perturbation_curve(x, o, FRACTIONS, seg_metrics, m, ctx.FILL).tolist()
                         for m in ("deletion", "insertion")} for k, o in orders.items()}
    timing["faithfulness"] = time.time() - t

    # 3. sanity: cascading randomisation + target randomisation (Grad-CAM + IG with IG_STEPS_SANITY)
    t = time.time()
    ref = explain(score, xt, base, IG_STEPS_SANITY)
    rnet = copy.deepcopy(net)
    rscore = OrganScore(rnet, c, mask)
    res["cascade"], cascade_maps = [], {}
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(rnet, prefixes, SEED + i) > 0, stage
        m = explain(rscore, xt, base, IG_STEPS_SANITY)
        res["cascade"].append({"stage": stage, **{k: {"spearman": rank_corr(ref[k], v), "ssim": ssim(ref[k], v)}
                                                  for k, v in m.items()}})
        cascade_maps |= {f"{stage}/{k}": v for k, v in m.items()}
    other = int(rng.choice([k for k in range(1, N_CLASSES) if k != c]))
    m = explain(OrganScore(net, other, mask), xt, base, IG_STEPS_SANITY)
    res["target_randomisation"] = {"class_id": other, **{k: {"spearman": rank_corr(ref[k], v), "ssim": ssim(ref[k], v)}
                                                          for k, v in m.items()}}
    timing["sanity"] = time.time() - t

    # 4. context and robustness: Dice vs reference mask and vs the unperturbed prediction
    t = time.time()
    others = (labels > 0) & ~mask
    perturbed = {
        "none": x,
        **{f"keep_{mm}mm_around_organ": ctx.keep_margin(x, mask, mm / 3) for mm in (0, 15, 30, 60)},
        "remove_other_structures": ctx.remove_labels(x, others),
        **{f"noise_{s}HU": ctx.add_noise(x, s, hu_std, SEED) for s in (25, 50, 100, 200)},
        **{f"shift_{d:+d}HU": ctx.shift_hu(x, d, hu_std) for d in (-100, -50, 50, 100)},
        **{f"resolution_x{f}": ctx.lower_resolution(x, f) for f in (2, 3)},
    }
    res["context"] = {}
    for k, xp in perturbed.items():
        pred = predict(net, xp[None]).argmax(0).numpy() == c
        res["context"][k] = {"dice_vs_gt": dice(pred, gt), "dice_vs_unperturbed": dice(pred, mask)}
    timing["context"] = time.time() - t

    res["timing_s"] = {**{k: round(v, 1) for k, v in timing.items()}, "total": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    # main maps in float32 (logit-sum attributions overflow float16); cascade maps only feed the viewer,
    # so they are stored scaled by their own max-abs in float16
    np.savez_compressed(out / "maps.npz", x=x, gt=gt, mask=mask, labels=labels.astype(np.uint8), **maps,
                        **{f"cascade/{k}": (v / max(np.abs(v).max(), 1e-12)).astype(np.float16) for k, v in cascade_maps.items()})
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"{case.name} {organ}: done in {res['timing_s']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path, nargs="+")
    ap.add_argument("--organs", nargs="+", default=["liver", "pancreas"])
    ap.add_argument("--out", type=Path, default=Path("runs"))
    a = ap.parse_args()
    torch.manual_seed(SEED)
    p = load_predictor(DEVICE)
    for case in a.cases:
        todo = [o for o in a.organs if not (a.out / f"{case.name}_{o}" / "results.json").exists()]
        if not todo:
            continue
        x_full, gt_full = preprocess(p, case / "ct.nii.gz", {o: case / f"segmentations/{o}.nii.gz" for o in CLASS_IDS})
        for organ in todo:
            run(p, case, organ, x_full, gt_full, a.out / f"{case.name}_{organ}")


if __name__ == "__main__":
    main()
