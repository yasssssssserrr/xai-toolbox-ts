"""Correctness gate: our organ-centred single-patch forward must reproduce nnU-Net's own sliding-window
prediction (and both should agree with the ground truth) before any attribution is trusted."""
import argparse
from pathlib import Path

import numpy as np
import torch

from xai_ts.metrics import dice
from xai_ts.model import CLASS_IDS, load_predictor, preprocess
from xai_ts.volume import crop, patch_around


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    a = ap.parse_args()
    p = load_predictor()
    x, gt = preprocess(p, a.case / "ct.nii.gz", {o: a.case / f"segmentations/{o}.nii.gz" for o in CLASS_IDS})
    patch = tuple(p.configuration_manager.patch_size)
    sl = patch_around(gt.shape, np.argwhere(gt > 0).mean(0), patch)
    with torch.no_grad():
        dev = next(p.network.parameters()).device
        ours = p.network(torch.from_numpy(crop(x, sl))[None].to(dev))[0].argmax(0).cpu().numpy()
        full = p.predict_sliding_window_return_logits(torch.from_numpy(x)).argmax(0).cpu().numpy()
    full, gt_p = crop(full, sl), crop(gt, sl)
    print(f"grid {gt.shape}, patch {patch}")
    for name, k in CLASS_IDS.items():
        print(f"{name:13s} ours-vs-sliding {dice(ours == k, full == k):.3f}  ours-vs-GT {dice(ours == k, gt_p == k):.3f}"
              f"  sliding-vs-GT {dice(full == k, gt_p == k):.3f}  GT-in-patch {(gt_p == k).sum() / max(1, (gt == k).sum()):.2f}")


if __name__ == "__main__":
    main()
