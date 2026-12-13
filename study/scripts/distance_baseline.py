"""Location-only baseline: rank voxels by distance to the predicted organ mask (nearest first, ties at
random) and run the same deletion/insertion curves as run_case.py. A map that only knows where the organ
is scores this well. Writes results/distance_baseline.json."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import run_case as rc
from gradcam_layers import interior
from xai_ts import context as ctx
from xai_ts.metrics import importance_order, perturbation_curve
from xai_ts.model import CLASS_IDS, load_predictor


def main() -> None:
    torch.manual_seed(rc.SEED)
    net, res = load_predictor(rc.DEVICE).network, {}
    for run in sorted(q.parent for q in Path("runs").glob("s*_*/maps.npz")):
        z, r = np.load(run / "maps.npz"), json.loads((run / "results.json").read_text())
        x, mask, c = z["x"], z["mask"], CLASS_IDS[r["organ"]]

        def seg(xp: np.ndarray) -> tuple[float, float]:
            lg = rc.predict(net, xp[None])
            return torch.softmax(lg, 0)[c][torch.from_numpy(mask)].mean().item(), 0.0

        order = importance_order(-distance_transform_edt(~mask), np.random.default_rng(rc.SEED))
        d = {m: interior(perturbation_curve(x, order, rc.FRACTIONS, seg, m, ctx.FILL)) for m in ("deletion", "insertion")}
        rnd = {m: [interior(v[m]) for k, v in r["curves"].items() if k.startswith("random_")] for m in d}
        res[run.name] = {**d, "del_beats_all_random": d["deletion"] < min(rnd["deletion"]),
                         "ins_beats_all_random": d["insertion"] > max(rnd["insertion"])}
        print(run.name, {k: round(v, 2) for k, v in d.items()}, flush=True)
    Path("results/distance_baseline.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
