"""Expected Gradients (Erion et al. 2021) with real-CT baselines: the organ-centred patches of the other 5 cases.
Per pair: map (saved to runs/<pair>/extra_maps.npz), mean-fill deletion/insertion, where the top voxels lie,
rank correlation with the input term mean|x - baseline|, cascading randomisation and other-class checks (8 samples,
same seed for the reference and the randomised model). Writes results/expected_gradients.json."""
import copy
import json
import sys
import time

import numpy as np
import torch

import run_case as rc
from common import OUT, RUNS, faithfulness, load_pair, location, pairs, prob_scorer, random_interior, rho
from xai_ts.attribution import OrganScore, expected_gradients
from xai_ts.metrics import rank_corr
from xai_ts.model import load_predictor
from xai_ts.sanity import CASCADE, randomise_

N_SAMPLES, N_SAMPLES_SANITY = 32, 8


def run_pair(net: torch.nn.Module, run) -> tuple[dict, np.ndarray]:
    maps, r, c, x = load_pair(run)
    mask, organ = maps["mask"], r["organ"]
    base = np.stack([np.load(p / "maps.npz")["x"] for p in sorted(RUNS.glob(f"s*_{organ}")) if p.name != run.name])
    xt, bt = torch.from_numpy(x)[None, None].to(rc.DEVICE), torch.from_numpy(base)[:, None].to(rc.DEVICE)
    score = OrganScore(net, c, mask)
    attr = expected_gradients(score, xt, bt, N_SAMPLES, rc.SEED)
    out = {"n_baselines": len(base), "input_term_spearman": rank_corr(attr, np.abs(x - base).mean(0)),
           **location(attr, mask), **faithfulness(x, attr, prob_scorer(net, c, mask), random_interior(r), rc.SEED), "cascade": []}
    ref = expected_gradients(score, xt, bt, N_SAMPLES_SANITY, rc.SEED)
    rnet = copy.deepcopy(net)
    rscore = OrganScore(rnet, c, mask)
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(rnet, prefixes, rc.SEED + i) > 0, stage
        out["cascade"].append({"stage": stage, "spearman": rank_corr(ref, expected_gradients(rscore, xt, bt, N_SAMPLES_SANITY, rc.SEED))})
    other = expected_gradients(OrganScore(net, r["target_randomisation"]["class_id"], mask), xt, bt, N_SAMPLES_SANITY, rc.SEED)
    out["other_class_spearman"] = rank_corr(ref, other)
    out["sampling_noise_spearman"] = rank_corr(ref, expected_gradients(score, xt, bt, N_SAMPLES_SANITY, rc.SEED + 1))
    return out, attr


def main() -> None:
    only = sys.argv[1:]  # optional pair names, for timing
    torch.manual_seed(rc.SEED)
    net = load_predictor(rc.DEVICE).network
    res = {}
    for run in [q for q in pairs() if not only or q.name in only]:
        t = time.time()
        res[run.name], attr = run_pair(net, run)
        extra = run / "extra_maps.npz"
        np.savez_compressed(extra, **{**(dict(np.load(extra)) if extra.exists() else {}), "expected_gradients": attr})
        v = res[run.name]
        print(run.name, round(v["deletion"], 2), round(v["insertion"], 2), round(v["cascade"][-1]["spearman"], 2), f"{time.time() - t:.0f}s", flush=True)
    if not only:
        (OUT / "expected_gradients.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
