"""Semantic occlusion: remove one predicted neighbouring structure at a time (noisy linear imputation, as in
road.py) and record how much the target organ's segmentation changes (1 - Dice against the unperturbed prediction).
Neighbours = predicted structures with >= MIN_VOXELS voxels within 60 mm of the organ. Each removal is paired with
a size-matched control: a compact blob of the same voxel count at a random place far from the organ, because
the size of the hole matters as well as what it contains. Writes results/semantic_occlusion.json."""
import json

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt
from totalsegmentator.map_to_binary import class_map

import run_case as rc
from common import OUT, load_pair, pairs
from xai_ts.impute import impute, neighbour_residual_sd
from xai_ts.metrics import dice
from xai_ts.model import load_predictor

NEAR_VOX, MIN_VOXELS, MIN_CONTROL_DIST = 20, 200, 15  # 60 mm at 3 mm spacing


def predict_mask(net: torch.nn.Module, x: np.ndarray, c: int) -> np.ndarray:
    with torch.no_grad():
        return (net(torch.from_numpy(x)[None, None].to(rc.DEVICE))[0].argmax(0) == c).cpu().numpy()


def blob(dist_to_organ: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray | None:
    """n voxels nearest to a random centre that lies at least MIN_CONTROL_DIST voxels from the organ."""
    far = np.argwhere(dist_to_organ > MIN_CONTROL_DIST)
    if len(far) == 0:
        return None
    centre = far[rng.integers(len(far))]
    d = ((np.indices(dist_to_organ.shape).reshape(3, -1).T - centre) ** 2).sum(1)
    out = np.zeros(dist_to_organ.size, bool)
    out[np.argpartition(d, n - 1)[:n]] = True
    return out.reshape(dist_to_organ.shape)


def run_pair(net: torch.nn.Module, run) -> list[dict]:
    maps, r, c, x = load_pair(run)
    mask, labels = maps["mask"], maps["labels"]
    dist, near = distance_transform_edt(~mask), binary_dilation(mask, iterations=NEAR_VOX)
    sd, rng, rows = neighbour_residual_sd(x), np.random.default_rng(rc.SEED), []
    names = class_map["total"]
    for lab in np.unique(labels[near]):
        region = labels == lab
        if lab in (0, c) or (region & near).sum() < MIN_VOXELS:
            continue
        ctrl = blob(dist, int(region.sum()), rng)
        row = {"structure": names[int(lab)], "voxels": int(region.sum()), "voxels_within_60mm": int((region & near).sum())}
        for tag, hole in (("removed", region), ("control", ctrl)):
            if hole is not None:
                row[tag] = 1 - dice(predict_mask(net, impute(x, ~hole, sd, rc.SEED, rc.DEVICE), c), mask)
        rows.append(row)
    return sorted(rows, key=lambda q: -q["removed"])


def main() -> None:
    torch.manual_seed(rc.SEED)
    net = load_predictor(rc.DEVICE).network
    res = {}
    for run in pairs():
        res[run.name] = run_pair(net, run)
        print(run.name, [(q["structure"], round(q["removed"], 2), round(q.get("control", -1), 2)) for q in res[run.name][:3]], flush=True)
    (OUT / "semantic_occlusion.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
