"""Grad-CAM at each of the 4 decoder stages, from the saved runs/<pair>/maps.npz: deletion/insertion against
the saved random-order curves, sanity checks (same cascade, seeds and other class as run_case.py), and where
the map's top voxels lie. Writes results/gradcam_layers.json."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr

import run_case as rc
from xai_ts import context as ctx
from xai_ts.attribution import OrganScore, grad_cam
from xai_ts.metrics import importance_order, perturbation_curve, rank_corr
from xai_ts.model import CLASS_IDS, load_predictor
from xai_ts.sanity import CASCADE, randomise_

LAYERS = [f"decoder.stages.{i}" for i in range(4)]


def interior(curve) -> float:
    return float(np.mean(np.asarray(curve)[1:-1, 0]))


def cams(score: OrganScore, xt: torch.Tensor) -> dict[str, np.ndarray]:
    return {L: grad_cam(score, rc.module(score.net, L), xt) for L in LAYERS}


def run_pair(net: torch.nn.Module, run: Path) -> dict:
    z, r = np.load(run / "maps.npz"), json.loads((run / "results.json").read_text())
    x, mask, c = z["x"], z["mask"], CLASS_IDS[r["organ"]]
    xt = torch.from_numpy(x)[None, None].to(rc.DEVICE)
    score = OrganScore(net, c, mask)

    def seg(xp: np.ndarray) -> tuple[float, float]:
        lg = rc.predict(net, xp[None])
        return torch.softmax(lg, 0)[c][torch.from_numpy(mask)].mean().item(), 0.0

    rnd = {m: [interior(v[m]) for k, v in r["curves"].items() if k.startswith("random_")] for m in ("deletion", "insertion")}
    with torch.no_grad():
        logit = net(xt)[0, c].cpu().numpy()
    near = binary_dilation(mask, iterations=5)  # 15 mm
    ref, rng, out = cams(score, xt), np.random.default_rng(rc.SEED), {}
    for L, cam in ref.items():
        o = importance_order(cam, rng)
        d = {m: interior(perturbation_curve(x, o, rc.FRACTIONS, seg, m, ctx.FILL)) for m in ("deletion", "insertion")}
        top = np.argsort(-cam.ravel())[: cam.size // 100]
        out[L] = {**d, "del_beats_all_random": d["deletion"] < min(rnd["deletion"]),
                  "ins_beats_all_random": d["insertion"] > max(rnd["insertion"]),
                  "top1pct_in_organ": float(mask.ravel()[top].mean()), "top1pct_within_15mm": float(near.ravel()[top].mean()),
                  "positive_fraction": float((cam > 0).mean()),
                  "spearman_vs_mask": float(spearmanr(cam.ravel(), mask.ravel()).statistic),
                  "spearman_vs_logit": float(spearmanr(cam.ravel(), logit.ravel()).statistic),
                  "cascade": []}
    rnet = copy.deepcopy(net)
    rscore = OrganScore(rnet, c, mask)
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(rnet, prefixes, rc.SEED + i) > 0, stage
        for L, cam in cams(rscore, xt).items():
            out[L]["cascade"].append({"stage": stage, "spearman": rank_corr(ref[L], cam)})
    other = cams(OrganScore(net, r["target_randomisation"]["class_id"], mask), xt)
    for L in LAYERS:
        out[L]["other_class_spearman"] = rank_corr(ref[L], other[L])
    out["random"] = {m: float(np.mean(v)) for m, v in rnd.items()}
    out["check_saved_stage1"] = {m: interior(r["curves"]["gradcam_decoder"][m]) for m in ("deletion", "insertion")}
    return out


def main() -> None:
    torch.manual_seed(rc.SEED)
    net = load_predictor(rc.DEVICE).network
    res = {}
    for run in sorted(q.parent for q in Path("runs").glob("s*_*/maps.npz")):
        res[run.name] = run_pair(net, run)
        print(run.name, {L: (round(v["deletion"], 2), round(v["insertion"], 2), round(v["cascade"][-1]["spearman"], 2))
                         for L, v in res[run.name].items() if L in LAYERS}, flush=True)
    Path("results/gradcam_layers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
