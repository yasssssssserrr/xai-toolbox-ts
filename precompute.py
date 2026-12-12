"""Stored maps for more organs: writes runs/<case>_<organ>/ here, in the layout build.py reads.

Same methods and settings as the audit (CAMs on four layers, IG 32 steps from a blurred baseline, occlusion 16), but
no Expected Gradients, faithfulness or sanity checks. Dice needs the organ's reference mask next to the CT.

usage: <xai-totalsegmentator venv python> precompute.py <case folder>... --organs spleen aorta ...
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import server  # also puts xai_ts on the path

LAYERS = ("decoder.stages.0", "decoder.stages.1", "decoder.stages.3", "encoder.stages.4")
MODES = ("gradcam", "hirescam", "layercam")


def reference_labels(case: Path, organs: list[str]):
    """The case's reference masks as one label map on the CT grid, and the organs it covers."""
    import nibabel as nib

    found = [o for o in organs if (case / "segmentations" / f"{o}.nii.gz").exists()]
    if not found:
        return None, found
    labels = np.zeros(nib.load(case / "ct.nii.gz").shape, np.uint8)
    for o in found:
        labels[np.asanyarray(nib.load(case / "segmentations" / f"{o}.nii.gz").dataobj) > 0] = server.CLASS_IDS[o]
    return labels, found


def explain_organ(case: Path, organ: str, x: np.ndarray, labels: np.ndarray, out: Path, gt: np.ndarray | None) -> None:
    import torch

    from xai_ts.attribution import OrganScore, grad_cams, integrated_gradients, occlusion
    from xai_ts.metrics import dice

    t0, c = time.time(), server.CLASS_IDS[organ]
    if (labels == c).sum() < server.MIN_ORGAN_VOXELS:
        return print(f"{case.name} {organ}: not found in this scan, skipped", flush=True)
    xp, mask = server.organ_patch(x, labels, c)
    if mask.sum() < server.MIN_ORGAN_VOXELS:
        return print(f"{case.name} {organ}: too little predicted, skipped", flush=True)
    net, device = server.model().network, server.STATE["device"]
    score, xt = OrganScore(net, c, mask), torch.from_numpy(xp)[None, None].to(device)
    modules = dict(net.named_modules())
    cams = {f"{mode}|{layer}": m for layer in LAYERS for mode, m in grad_cams(score, modules[layer], xt, MODES).items()}
    base = torch.from_numpy(gaussian_filter(xp, 5).astype(np.float32))[None, None].to(device)
    ig, _ = integrated_gradients(score, xt, base, 32)
    lo, hi = np.argwhere(mask).min(0), np.argwhere(mask).max(0)
    box = tuple(slice(max(0, a - 8), min(n, b + 9)) for a, b, n in zip(lo, hi, xp.shape))
    occ = occlusion(score, xt, box, 16, 0.0)

    from xai_ts.volume import patch_around

    patch = tuple(server.model().configuration_manager.patch_size)
    sl = patch_around(labels.shape, np.argwhere(labels == c).mean(0), patch)
    full = np.zeros(labels.shape, bool)
    inside = tuple(slice(max(0, s.start), min(n, s.stop)) for s, n in zip(sl, labels.shape))
    full[inside] = mask[tuple(slice(i.start - s.start, i.stop - s.start) for i, s in zip(inside, sl))]

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "maps.npz", x=xp, mask=mask, integrated_gradients=ig, occlusion=occ)
    np.savez_compressed(out / "extra_maps.npz", **cams)
    res = {"case": case.name, "organ": organ, "class_id": c, "mask_voxels": int(mask.sum()),
           "dice_pred_vs_gt": None if gt is None else dice(full, gt == c),
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "timing_s": {"total": round(time.time() - t0, 1)}}
    (out / "results.json").write_text(json.dumps(res, indent=1))  # written last: its presence marks a finished run
    print(f"{case.name} {organ}: done in {res['timing_s']['total']} s, Dice {res['dice_pred_vs_gt']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", type=Path, nargs="+", help="folders holding ct.nii.gz")
    ap.add_argument("--organs", nargs="+", required=True, choices=sorted(server.CLASS_IDS), metavar="ORGAN")
    a = ap.parse_args()
    for case in a.cases:
        todo = [o for o in a.organs if not any((r / f"{case.name}_{o}" / "results.json").exists() for r in server.RUN_ROOTS)]
        if not todo:
            continue
        reference, referenced = reference_labels(case, todo)
        x, labels, *gt = server.scan_ct(case / "ct.nii.gz", reference=reference)
        for organ in todo:
            explain_organ(case, organ, x, labels, server.HERE / "runs" / f"{case.name}_{organ}",
                          gt[0] if organ in referenced else None)


if __name__ == "__main__":
    main()
