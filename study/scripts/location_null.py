"""Location-matched null test (see README): for each ranking, compare its ROAD (MoRF, LeRF) and mean-fill
(deletion, insertion) scores with N_NULL orderings that keep the ranking's distance-shell profile but are random
within each shell. Run for the trained network's map and for the map of the fully randomised network, both scored
by the trained network. Controls: random order and the signed-distance ranking, which should differ from their null
by about 0. Writes results/location_null.json. Usage: location_null.py [--null N] [pair ...]"""
import argparse
import copy
import json
import time

import numpy as np
import torch

import run_case as rc
from common import OUT, RUNS, interior, load_pair, pairs, prob_scorer
from xai_ts import context as ctx
from xai_ts.attribution import OrganScore, expected_gradients, grad_cams, occlusion
from xai_ts.impute import neighbour_residual_sd, road_curve
from xai_ts.location import matched_null, shells, signed_distance
from xai_ts.metrics import importance_order, perturbation_curve
from xai_ts.model import load_predictor
from xai_ts.sanity import CASCADE, randomise_
from road import ROAD_FRACTIONS

RANKINGS = ["gradcam/decoder.stages.3", "layercam/decoder.stages.0", "layercam/decoder.stages.1", "layercam/decoder.stages.2",
            "hirescam/decoder.stages.2", "integrated_gradients", "expected_gradients", "occlusion"]
METRICS = ("road_morf", "road_lerf", "deletion", "insertion")


def evaluate(x, order, lorder, score, sd, device, mean_fill: bool) -> dict:
    """Scores of one ordering pair (order = most relevant first, lorder = least relevant first)."""
    road = lambda o: float(np.mean([p for p, _ in road_curve(x, o, ROAD_FRACTIONS, score, sd, rc.SEED, device)]))
    out = {"road_morf": road(order), "road_lerf": road(lorder)}
    if mean_fill:
        out |= {m: interior(perturbation_curve(x, order, rc.FRACTIONS, score, m, ctx.FILL)) for m in ("deletion", "insertion")}
    return out


def test_ranking(x, amap, shell, score, sd, device, n_null: int, mean_fill: bool) -> dict:
    rng = np.random.default_rng(rc.SEED)
    order, lorder = importance_order(amap, rng), importance_order(-amap, rng)
    own = evaluate(x, order, lorder, score, sd, device, mean_fill)
    nulls = [evaluate(x, matched_null(order, shell, np.random.default_rng([rc.SEED, i])),
                      matched_null(lorder, shell, np.random.default_rng([rc.SEED, 100 + i])), score, sd, device, mean_fill) for i in range(n_null)]
    res = {"map": own, "null_mean": {m: float(np.mean([n[m] for n in nulls])) for m in own}}
    res["diff"] = {m: own[m] - res["null_mean"][m] for m in own}
    res["gap_diff"] = res["diff"]["road_lerf"] - res["diff"]["road_morf"]
    gaps = [n["road_lerf"] - n["road_morf"] for n in nulls]
    res["beats_all_nulls_gap"] = bool(own["road_lerf"] - own["road_morf"] > max(gaps))
    return res


def randomised_maps(net, c, mask, xt, baselines, box) -> dict[str, np.ndarray]:
    rnet = copy.deepcopy(net)
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(rnet, prefixes, rc.SEED + i) > 0, stage
    rscore = OrganScore(rnet, c, mask)
    maps = {f"{m}/{L}": v for L in (f"decoder.stages.{i}" for i in range(4)) for m, v in grad_cams(rscore, rc.module(rnet, L), xt).items()}
    maps["expected_gradients"] = expected_gradients(rscore, xt, baselines, 32, rc.SEED)
    maps["occlusion"] = occlusion(rscore, xt, box, rc.OCC_BLOCK, ctx.FILL)
    return maps


def run_pair(net, run, n_null: int) -> dict:
    maps, r, c, x = load_pair(run)
    mask, organ = maps["mask"], r["organ"]
    extra = np.load(run / "extra_maps.npz")
    trained = {**{k: maps[k] for k in ("integrated_gradients", "occlusion")}, **{k.replace("|", "/"): extra[k] for k in extra.files}}
    shell, sdist = shells(signed_distance(mask)), neighbour_residual_sd(x)
    score = prob_scorer(net, c, mask)
    xt = torch.from_numpy(x)[None, None].to(rc.DEVICE)
    base = torch.from_numpy(np.stack([np.load(p / "maps.npz")["x"] for p in sorted(RUNS.glob(f"s*_{organ}")) if p.name != run.name]))[:, None].to(rc.DEVICE)
    zz, yy, xx = np.nonzero(mask)
    box = tuple(slice(max(0, lo - rc.OCC_BLOCK // 2), min(n, hi + 1 + rc.OCC_BLOCK // 2))
                for lo, hi, n in zip((zz.min(), yy.min(), xx.min()), (zz.max(), yy.max(), xx.max()), x.shape))
    rand = randomised_maps(net, c, mask, xt, base, box)
    z = np.load(run / "maps.npz")
    rand["integrated_gradients"] = z["cascade/encoder.0/integrated_gradients"].astype(np.float32)  # saved by run_case.py, 8 steps
    out = {"trained": {}, "randomised": {}, "controls": {}}
    for k in RANKINGS:
        out["trained"][k] = test_ranking(x, trained[k], shell, score, sdist, rc.DEVICE, n_null, True)
        out["randomised"][k] = test_ranking(x, rand[k], shell, score, sdist, rc.DEVICE, n_null, False)
    out["controls"]["signed_distance"] = test_ranking(x, -signed_distance(mask), shell, score, sdist, rc.DEVICE, n_null, True)
    out["controls"]["random"] = test_ranking(x, np.random.default_rng(rc.SEED).random(x.shape).astype(np.float32), shell, score, sdist, rc.DEVICE, n_null, True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="*")
    ap.add_argument("--null", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(rc.SEED)
    net, res = load_predictor(rc.DEVICE).network, {}
    for run in [q for q in pairs() if not a.pairs or q.name in a.pairs]:
        t = time.time()
        res[run.name] = run_pair(net, run, a.null)
        g = lambda v, k: round(res[run.name][v][k]["gap_diff"], 2)
        print(run.name, "gap minus null, trained:", {k.split("/")[0][:4] + k[-1]: g("trained", k) for k in RANKINGS[:3]}, "randomised:", g("randomised", RANKINGS[0]),
              "controls:", {k: round(v["gap_diff"], 2) for k, v in res[run.name]["controls"].items()}, f"{time.time() - t:.0f}s", flush=True)
    if not a.pairs:
        (OUT / "location_null.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
