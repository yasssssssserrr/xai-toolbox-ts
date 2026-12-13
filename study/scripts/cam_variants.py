"""Seg-Grad-CAM, HiResCAM and LayerCAM at the 4 decoder stages and the bottleneck, per pair: maps (saved to
runs/<pair>/extra_maps.npz for road.py), mean-fill deletion/insertion for the two new modes, where the top voxels
lie, rank correlation with the organ's masked logit map, and the same sanity checks as run_case.py
(cascading randomisation, other class). Writes results/cam_variants.json."""
import copy
import json
import sys
import time

import numpy as np
import torch

import run_case as rc
from common import OUT, faithfulness, load_pair, location, pairs, prob_scorer, random_interior, rho
from xai_ts.attribution import OrganScore, grad_cams
from xai_ts.metrics import rank_corr
from xai_ts.model import load_predictor
from xai_ts.sanity import CASCADE, randomise_

LAYERS = [f"decoder.stages.{i}" for i in range(4)] + ["encoder.stages.4"]
NEW_MODES = ("hirescam", "layercam")  # mean-fill curves for plain Seg-Grad-CAM are in gradcam_layers.json


def cams(score: OrganScore, xt: torch.Tensor) -> dict[str, np.ndarray]:
    return {f"{m}/{L}": v for L in LAYERS for m, v in grad_cams(score, rc.module(score.net, L), xt).items()}


def run_pair(net: torch.nn.Module, run) -> tuple[dict, dict]:
    maps, r, c, x = load_pair(run)
    mask = maps["mask"]
    xt = torch.from_numpy(x)[None, None].to(rc.DEVICE)
    score, ps, rnd = OrganScore(net, c, mask), prob_scorer(net, c, mask), random_interior(r)
    with torch.no_grad():
        logit = net(xt)[0, c]
        masked_logit = ((logit - net.decoder.seg_layers[-1].bias[c]) * torch.from_numpy(mask).to(rc.DEVICE)).cpu().numpy()
        logit = logit.cpu().numpy()
    ref = cams(score, xt)
    out = {k: {**location(v, mask), "spearman_vs_logit": rho(v, logit), "spearman_vs_masked_logit": rho(v, masked_logit),
               "positive_fraction": float((v > 0).mean()), "cascade": []} for k, v in ref.items()}
    for k, v in ref.items():
        if k.split("/")[0] in NEW_MODES:
            out[k] |= faithfulness(x, v, ps, rnd, rc.SEED)
    rnet = copy.deepcopy(net)
    rscore = OrganScore(rnet, c, mask)
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(rnet, prefixes, rc.SEED + i) > 0, stage
        for k, v in cams(rscore, xt).items():
            out[k]["cascade"].append({"stage": stage, "spearman": rank_corr(ref[k], v)})
    other = cams(OrganScore(net, r["target_randomisation"]["class_id"], mask), xt)
    for k in ref:
        out[k]["other_class_spearman"] = rank_corr(ref[k], other[k])
    return out, ref


def main() -> None:
    only = sys.argv[1:]  # optional pair names, for timing
    torch.manual_seed(rc.SEED)
    net = load_predictor(rc.DEVICE).network
    res = {}
    for run in [q for q in pairs() if not only or q.name in only]:
        t = time.time()
        res[run.name], ref = run_pair(net, run)
        extra = run / "extra_maps.npz"
        np.savez_compressed(extra, **{**(dict(np.load(extra)) if extra.exists() else {}), **{k.replace("/", "|"): v for k, v in ref.items()}})
        print(run.name, {k: round(v["deletion"], 2) for k, v in res[run.name].items() if "deletion" in v and k.endswith("stages.3")}, f"{time.time() - t:.0f}s", flush=True)
    if not only:
        (OUT / "cam_variants.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
