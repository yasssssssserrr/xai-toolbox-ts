"""CPU-only: how much of each saved map is location, and what is left of the trained-vs-randomised-weights
correlation once the distance shells are removed. Writes results/location_cpu.json."""
import json
from pathlib import Path

import numpy as np

from xai_ts.location import location_share, residual_correlation, shells, signed_distance

RUNS, OUT = Path("runs"), Path("results")
RANDOMISED = {"gradcam_decoder": "cascade/encoder.0/gradcam_decoder", "gradcam_bottleneck": "cascade/encoder.0/gradcam_bottleneck",
              "integrated_gradients": "cascade/encoder.0/integrated_gradients"}  # saved by run_case.py (IG with 8 steps)


def main() -> None:
    res = {}
    for run in sorted(q.parent for q in RUNS.glob("s*_*/maps.npz")):
        z = np.load(run / "maps.npz")
        sh = shells(signed_distance(z["mask"]))
        maps = {k: z[k] for k in ("gradcam_decoder", "gradcam_bottleneck", "integrated_gradients", "occlusion")}
        if (run / "extra_maps.npz").exists():
            e = np.load(run / "extra_maps.npz")
            maps |= {k.replace("|", "/"): e[k] for k in e.files}
        res[run.name] = {k: {"location_share": location_share(v, sh)} for k, v in maps.items()}
        for k, rk in RANDOMISED.items():
            res[run.name][k]["residual_corr_trained_vs_randomised"] = residual_correlation(maps[k], z[rk].astype(np.float32), sh)
            res[run.name][k]["plain_corr_trained_vs_randomised"] = residual_correlation(maps[k], z[rk].astype(np.float32), np.zeros_like(sh))
        print(run.name, {k: round(v["location_share"], 2) for k, v in res[run.name].items() if k in ("gradcam/decoder.stages.3", "layercam/decoder.stages.3", "integrated_gradients", "expected_gradients")}, flush=True)
    (OUT / "location_cpu.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
