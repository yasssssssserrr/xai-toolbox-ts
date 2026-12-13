"""Faithfulness tests for the liver and pancreas runs precomputed here, and Expected Gradients maps for every other organ.

Runs the sibling project's own experiment functions on each stored patch and mask, and writes only under ./runs.
One difference to the first 6 cases: there the patch is centred on the reference mask, here on the predicted one.
Resumable. usage: <xai-totalsegmentator venv python> audit.py [run names...]
"""
import copy
import json
import sys
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

ONLY, sys.argv = sys.argv[1:], sys.argv[:1]  # build.py would read a run name as the sibling's path

import server  # noqa: E402  (puts xai_ts on the path)

sys.path.insert(0, str(server.REPO / "scripts"))

AUDITED = ("liver", "pancreas")
N_BASELINES = 5  # as in the sibling's audit: the other 5 of its 6 cases
RUNS = server.HERE / "runs"


def replace(path, write) -> None:
    """Write through a temporary file: an interrupted run must not leave a half-written result."""
    part = path.with_name("part_" + path.name)
    write(part)
    part.replace(path)


def add_expected_gradients(net, run, organ: str, c: int):
    """Stores the map in extra_maps.npz; returns (map, baselines on the GPU)."""
    import run_case as rc
    from xai_ts.attribution import OrganScore, expected_gradients

    z = np.load(run / "maps.npz")
    others = [p for root in server.RUN_ROOTS for p in sorted(root.glob(f"s*_{organ}"))
              if p.name != run.name and (p / "maps.npz").exists()]
    pick = np.random.default_rng(rc.SEED).permutation(len(others))[:N_BASELINES]
    base = torch.from_numpy(np.stack([np.load(others[i] / "maps.npz")["x"] for i in pick]))[:, None].to(rc.DEVICE)
    extra = dict(np.load(run / "extra_maps.npz"))
    if "expected_gradients" not in extra:
        xt = torch.from_numpy(z["x"])[None, None].to(rc.DEVICE)
        extra["expected_gradients"] = expected_gradients(OrganScore(net, c, z["mask"]), xt, base, 32, rc.SEED)
        replace(run / "extra_maps.npz", lambda p: np.savez_compressed(p, **extra))
    return extra["expected_gradients"], base


def prerequisites(net, run, c: int) -> None:
    """What the sibling's run_case.py records and the follow-up experiments read: curves, cascade, other class."""
    import run_case as rc
    from xai_ts import context as ctx
    from xai_ts.attribution import OrganScore
    from xai_ts.metrics import importance_order, perturbation_curve, rank_corr
    from xai_ts.sanity import CASCADE, randomise_

    r = json.loads((run / "results.json").read_text())
    if "gradcam_decoder" in r.get("curves", {}):
        return
    z = np.load(run / "maps.npz")
    x, mask = z["x"], z["mask"]
    m = torch.from_numpy(mask).to(rc.DEVICE)

    @torch.no_grad()
    def seg(xp):
        lg = net(torch.from_numpy(xp)[None, None].to(rc.DEVICE))[0]
        return float(torch.exp(lg[c] - torch.logsumexp(lg, 0))[m].mean()), 0.0

    rng = np.random.default_rng(rc.SEED)
    cams = np.load(run / "extra_maps.npz")
    maps = {"integrated_gradients": z["integrated_gradients"], "occlusion": z["occlusion"],
            "gradcam_decoder": cams["gradcam|decoder.stages.1"], "gradcam_bottleneck": cams["gradcam|encoder.stages.4"]}
    orders = {k: importance_order(v, rng) for k, v in maps.items()}
    orders |= {f"random_{i}": rng.permutation(x.size) for i in range(rc.N_RANDOM_ORDERS)}
    r["fractions"] = rc.FRACTIONS.tolist()
    r["curves"] = {k: {mode: perturbation_curve(x, o, rc.FRACTIONS, seg, mode, ctx.FILL).tolist()
                       for mode in ("deletion", "insertion")} for k, o in orders.items()}
    xt = torch.from_numpy(x)[None, None].to(rc.DEVICE)
    base = torch.from_numpy(gaussian_filter(x, rc.IG_BASELINE_BLUR_VOX).astype(np.float32))[None, None].to(rc.DEVICE)
    ref = rc.explain(OrganScore(net, c, mask), xt, base, rc.IG_STEPS_SANITY)
    broken = copy.deepcopy(net)
    score = OrganScore(broken, c, mask)
    r["cascade"] = []
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(broken, prefixes, rc.SEED + i) > 0, stage
        maps = rc.explain(score, xt, base, rc.IG_STEPS_SANITY)
        r["cascade"].append({"stage": stage, **{k: {"spearman": rank_corr(ref[k], v)} for k, v in maps.items()}})
    r["target_randomisation"] = {"class_id": int(rng.choice([k for k in range(1, rc.N_CLASSES) if k != c]))}
    replace(run / "results.json", lambda p: p.write_text(json.dumps(r, indent=1)))


def audit_run(net, run, c: int, eg_map, baselines) -> dict:
    import cam_variants
    import common
    import gradcam_layers
    import road
    import run_case as rc
    from xai_ts import context as ctx
    from xai_ts.attribution import OrganScore, expected_gradients
    from xai_ts.metrics import importance_order, perturbation_curve, rank_corr
    from xai_ts.sanity import CASCADE, randomise_

    maps, r, _, x = common.load_pair(run)
    mask = maps["mask"]
    prob, rnd = common.prob_scorer(net, c, mask), common.random_interior(r)
    xt = torch.from_numpy(x)[None, None].to(rc.DEVICE)
    eg = {**common.faithfulness(x, eg_map, prob, rnd, rc.SEED), "cascade": []}
    ref = expected_gradients(OrganScore(net, c, mask), xt, baselines, 8, rc.SEED)
    broken = copy.deepcopy(net)
    score = OrganScore(broken, c, mask)
    for i, (stage, prefixes) in enumerate(CASCADE):
        assert randomise_(broken, prefixes, rc.SEED + i) > 0, stage
        eg["cascade"].append({"stage": stage, "spearman": rank_corr(ref, expected_gradients(score, xt, baselines, 8, rc.SEED))})
    order = importance_order(-distance_transform_edt(~mask), np.random.default_rng(rc.SEED))
    distance = {mode: common.interior(perturbation_curve(x, order, rc.FRACTIONS, prob, mode, ctx.FILL))
                for mode in ("deletion", "insertion")}
    return {"expected_gradients": eg, "distance_baseline": distance, "road": road.run_pair(net, run),
            "cam_variants": cam_variants.run_pair(net, run)[0], "gradcam_layers": gradcam_layers.run_pair(net, run)}


def main() -> None:
    net = server.model().network  # loads xai_ts.model before anything imports nnunet
    torch.manual_seed(0)
    todo = sorted((p.parent for p in RUNS.glob("s*_*/results.json") if not ONLY or p.parent.name in ONLY),
                  key=lambda p: (not p.name.endswith(AUDITED), p.name))  # liver and pancreas first
    for n, run in enumerate(todo):
        r = json.loads((run / "results.json").read_text())
        organ, c, t = r["organ"], r["class_id"], time.time()
        if (run / "audit.json").exists():
            continue
        eg_map, baselines = add_expected_gradients(net, run, organ, c)
        if organ in AUDITED:
            prerequisites(net, run, c)
            out = audit_run(net, run, c, eg_map, baselines)
            replace(run / "audit.json", lambda p: p.write_text(json.dumps(out, indent=1)))
        print(f"{n + 1}/{len(todo)} {run.name} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
