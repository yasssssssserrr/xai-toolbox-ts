"""Build a self-contained, offline XAI viewer for TotalSegmentator from saved runs.

Reads (read-only) runs/<case>_<organ>/{maps.npz,extra_maps.npz,results.json} of the xai-totalsegmentator repo
and the method registry methods.json, and writes data.js plus cases/<run>.js next to this file (index.html loads
them, one case at a time).
Add a method or layer option by adding it to methods.json; no code change needed.
Needs numpy and scipy only. No network access of any kind.

usage: python build.py [path-to-xai-totalsegmentator]
"""
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

import analysis

HERE = Path(__file__).parent
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "xai-totalsegmentator"
Z_STEP, MARGIN = int(os.environ.get("XAI_Z_STEP", "3")), 8  # 1 keeps every slice (3x the file size)


def u8(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, np.uint8).tobytes()).decode()


def norm(m: np.ndarray, signed: bool) -> np.ndarray:
    a = np.abs(m) if signed else np.clip(m, 0, None)
    hi = np.percentile(a, 99.5)
    return np.clip(a / hi, 0, 1) if hi > 0 else a * 0


def span(mask: np.ndarray, axis: int) -> np.ndarray:
    return np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]


def crop_slices(mask: np.ndarray) -> tuple[list[int], slice, slice]:
    """Axial slices (every Z_STEP-th) and in-plane box around the predicted organ; shared with server.py."""
    zs, ys, xs = (span(mask, i) for i in range(3))
    zi = list(range(max(0, zs.min() - MARGIN), min(mask.shape[0], zs.max() + MARGIN + 1), Z_STEP))
    return zi, slice(max(0, ys.min() - MARGIN), ys.max() + MARGIN + 1), slice(max(0, xs.min() - MARGIN), xs.max() + MARGIN + 1)


def width_mm(mask: np.ndarray) -> int:
    """Width of the thickest part of the structure: twice the deepest voxel's distance to the outside."""
    return int(round((2 * distance_transform_edt(np.pad(mask, 1)).max() - 1) * analysis.VOXEL_MM))


def map_ids(method: dict) -> list[tuple[str, str]]:
    """(map id, source key) for every option of a method; id is '<method>' or '<method>/<key>'."""
    if "param" in method:
        return [(f"{method['id']}/{o['key']}", o["key"]) for o in method["param"]["options"]]
    return [(method["id"], method["key"])]


def build_run(run: Path, methods: list[dict]) -> dict | None:
    npz, res = run / "maps.npz", run / "results.json"
    if not (npz.exists() and res.exists()):
        return None
    files = {"maps.npz": np.load(npz)}
    extra = run / "extra_maps.npz"
    if extra.exists():
        files["extra_maps.npz"] = np.load(extra)
    d, r = files["maps.npz"], json.loads(res.read_text())
    mask = d["mask"].astype(bool)
    zi, yy, xx = crop_slices(mask)
    crop = lambda v: v[zi][:, yy, xx]  # noqa: E731
    lo, hi = np.percentile(d["x"], [1, 99.5])
    ct = np.clip((d["x"] - lo) / (hi - lo), 0, 1)
    maps = {}
    for m in methods:
        for mid, key in map_ids(m):
            if m["source"] == "builtin":
                maps[mid] = norm(1.0 / (1.0 + distance_transform_edt(~mask)), signed=False)
            elif m["source"] in files and key in files[m["source"]].files:
                maps[mid] = norm(files[m["source"]][key], signed=bool(m.get("signed")))
            else:
                print(f"{run.name}: {mid} not computed, skipped")
    # share of squared attribution inside the predicted organ (location, not explanation)
    inside = {k: float((v[mask] ** 2).sum() / max((v**2).sum(), 1e-12)) for k, v in maps.items()}
    return {
        "id": run.name, "case": r["case"], "organ": r["organ"], "shape": list(crop(ct).shape),
        "dice": r["dice_pred_vs_gt"], "mask_voxels": r["mask_voxels"], "width_mm": width_mm(mask), "device": r.get("device"),
        "timing_s": r.get("timing_s"), "inside_mass": inside,
        "ct": u8(crop(ct) * 255), "mask": u8(crop(mask) * 255),
        "maps": {k: u8(crop(v) * 255) for k, v in maps.items()},
    }


def global_analysis(found: dict[str, Path], methods: list[dict]) -> dict:
    """Distance profiles for every organ with enough cases; statistics for the organs the audit scored."""
    profiles, metrics = {}, {}
    wanted = [m for m in methods if m["id"] in {i for i, _, _ in analysis.METHODS}]
    for name, run in sorted(found.items()):
        if not ((run / "maps.npz").exists() and (run / "results.json").exists()):
            continue
        r = json.loads((run / "results.json").read_text())
        files = {f: np.load(run / f) for f in ("maps.npz", "extra_maps.npz") if (run / f).exists()}
        mask = files["maps.npz"]["mask"].astype(bool)
        for m in wanted:
            if m["source"] == "builtin":
                amap = norm(1.0 / (1.0 + distance_transform_edt(~mask)), signed=False)
            else:
                key = m["param"]["options"][m["param"]["default"]]["key"] if "param" in m else m["key"]
                if m["source"] not in files or key not in files[m["source"]].files:
                    continue
                amap = norm(files[m["source"]][key], signed=bool(m.get("signed")))
            profiles.setdefault(r["organ"], {}).setdefault(m["id"], {})[r["case"]] = analysis.distance_profile(amap, mask)
        if "curves" in r:
            metrics.setdefault(r["organ"], {})[r["case"]] = analysis.case_metrics(run, REPO / "results")
    organs = {}
    for organ, per_method in profiles.items():
        kept = {m: analysis.aggregate_profiles(p) for m, p in per_method.items() if len(p) >= analysis.MIN_CASES}
        if kept:
            organs[organ] = {"profiles": kept, "stats": analysis.statistics(metrics[organ]) if organ in metrics else None}
    return {"edges_mm": analysis.EDGES_MM.tolist(), "methods": [[i, l] for i, l, _ in analysis.METHODS],
            "metrics": analysis.METRICS, "organs": organs}


def main() -> None:
    methods = json.loads((HERE / "methods.json").read_text(encoding="utf-8"))
    found = {p.name: p for root in (REPO / "runs", HERE / "runs") for p in root.glob("s*_*")}  # local ones win
    runs = [b for _, p in sorted(found.items()) if (b := build_run(p, methods))]
    if not runs:
        sys.exit(f"no runs found under {REPO / 'runs'}")
    (HERE / "cases").mkdir(exist_ok=True)
    maps_each = sum(len(r["maps"]) for r in runs) // len(runs)
    sizes = []
    for r in runs:
        volumes = {k: r.pop(k) for k in ("ct", "mask", "maps")}
        f = HERE / "cases" / f"{r['id']}.js"
        text = f"(window.XAI_CASES=window.XAI_CASES||{{}})[{json.dumps(r['id'])}]={json.dumps(volumes)};"
        f.write_text(text, encoding="utf-8")
        r["v"] = hashlib.sha256(text.encode()).hexdigest()[:8]  # the page asks for this version of the case file
        sizes.append(f.stat().st_size)
    data = {"methods": methods, "global": global_analysis(found, methods), "runs": runs}
    (HERE / "data.js").write_text("window.XAI=" + json.dumps(data) + ";", encoding="utf-8")
    print(f"{len(runs)} runs, {maps_each} maps each, largest case file {max(sizes) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
