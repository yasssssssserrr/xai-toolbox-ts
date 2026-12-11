"""ROAD-style faithfulness (Rong et al. 2022) in 3D: remove the most relevant (MoRF) or least relevant (LeRF)
voxels by noisy linear imputation instead of a flat fill. A faithful map has a low MoRF score and a high LeRF
score; also reported against ranking by distance to the organ and against random orders.
Needs the maps saved by cam_variants.py and expected_gradients.py. Writes results/road.json."""
import json
import sys
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import run_case as rc
from common import OUT, load_pair, pairs, prob_scorer
from xai_ts.impute import neighbour_residual_sd, road_curve
from xai_ts.metrics import importance_order
from xai_ts.model import load_predictor

ROAD_FRACTIONS = np.array([0.02, 0.05, 0.1, 0.2, 0.5])
N_RANDOM = 3


def run_pair(net: torch.nn.Module, run) -> dict:
    maps, r, c, x = load_pair(run)
    mask = maps["mask"]
    extra = np.load(run / "extra_maps.npz")
    rankings = {"integrated_gradients": maps["integrated_gradients"], "occlusion": maps["occlusion"],
                **{k.replace("|", "/"): extra[k] for k in extra.files}, "distance_to_organ": -distance_transform_edt(~mask)}
    sd, score, rng = neighbour_residual_sd(x), prob_scorer(net, c, mask), np.random.default_rng(rc.SEED)

    def curve(order: np.ndarray) -> float:
        return float(np.mean([p for p, _ in road_curve(x, order, ROAD_FRACTIONS, score, sd, rc.SEED, rc.DEVICE)]))

    out = {"noise_sd": sd}
    for k, m in rankings.items():
        morf = curve(importance_order(m, rng))
        lerf = curve(importance_order(-m, rng))
        out[k] = {"morf": morf, "lerf": lerf, "gap": lerf - morf}
    out["random"] = float(np.mean([curve(rng.permutation(x.size)) for _ in range(N_RANDOM)]))
    return out


def main() -> None:
    only = sys.argv[1:]  # optional pair names, for timing
    torch.manual_seed(rc.SEED)
    net = load_predictor(rc.DEVICE).network
    res = {}
    for run in [q for q in pairs() if not only or q.name in only]:
        t = time.time()
        res[run.name] = run_pair(net, run)
        v = res[run.name]
        print(run.name, {k: round(v[k]["gap"], 2) for k in ("distance_to_organ", "expected_gradients", "gradcam/decoder.stages.3")},
              "random", round(v["random"], 2), f"{time.time() - t:.0f}s", flush=True)
    if not only:
        (OUT / "road.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
