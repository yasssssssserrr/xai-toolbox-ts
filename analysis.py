"""Global analysis over the example cases: distance profiles, consistency and descriptive statistics.

Only reads saved maps and the audit's result files; nothing is recomputed on a model. See docs/GLOBAL.md.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr, t as student_t

VOXEL_MM = 3.0
EDGES_MM = np.arange(-30, 63, 6)  # signed distance to the predicted organ surface, negative inside
MIN_CASES = 3

# (id, label, key in the audit's result files); layers fixed in advance: the audit's and the viewer's default
METHODS = [("seg_gradcam", "Grad-CAM (decoder stage 1)", "gradcam/decoder.stages.1"),
           ("layercam", "LayerCAM (decoder stage 1)", "layercam/decoder.stages.1"),
           ("hirescam", "HiResCAM (decoder stage 1)", "hirescam/decoder.stages.1"),
           ("integrated_gradients", "Integrated Gradients", "integrated_gradients"),
           ("expected_gradients", "Expected Gradients", "expected_gradients"),
           ("distance", "Distance to organ (baseline)", "distance_to_organ"),
           ("occlusion", "Occlusion (context)", "occlusion"),
           ("random", "Random order (context)", "random")]
METRICS = [("road_gap", "ROAD gap", "higher"), ("deletion", "Deletion", "lower"), ("insertion", "Insertion", "higher"),
           ("randomised", "|Spearman| after weight randomisation, closer to 0", "lower")]


def t_ci(values) -> dict:
    """n, mean, sample SD and the t-based 95% interval of the mean (no interval below two values)."""
    v = np.asarray(list(values), float)
    n = len(v)
    out = {"n": n, "mean": float(v.mean()) if n else None, "sd": None, "lo": None, "hi": None}
    if n > 1:
        sd = float(v.std(ddof=1))
        half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        out.update(sd=sd, lo=out["mean"] - half, hi=out["mean"] + half)
    return out


def paired(a: dict, b: dict, cases: list[str], better: str) -> dict:
    """Per-case differences a - b on the cases both have; the rest are listed, not dropped silently."""
    both = [c for c in cases if a.get(c) is not None and b.get(c) is not None]
    diff = [a[c] - b[c] for c in both]
    wins = sum(d > 0 if better == "higher" else d < 0 for d in diff)
    return {**t_ci(diff), "wins": wins, "missing": [c for c in cases if c not in both]}


def distance_profile(amap: np.ndarray, mask: np.ndarray) -> list:
    """Mean attribution (map scaled to mean 1) in bins of signed distance to the organ surface; None for empty bins."""
    signed = (distance_transform_edt(~mask) - distance_transform_edt(mask)) * VOXEL_MM
    total = amap.mean()
    scaled = amap / total if total > 0 else amap
    out = []
    for lo, hi in zip(EDGES_MM[:-1], EDGES_MM[1:]):
        sel = (signed >= lo) & (signed < hi)
        out.append(float(scaled[sel].mean()) if sel.any() else None)
    return out


def consistency(profiles: list[list]) -> dict | None:
    """Pairwise Spearman between the cases' profiles (on the bins both have)."""
    values = []
    for p, q in combinations(profiles, 2):
        keep = [(x, y) for x, y in zip(p, q) if x is not None and y is not None]
        x, y = zip(*keep) if keep else ((), ())
        if len(set(x)) > 1 and len(set(y)) > 1:
            values.append(float(spearmanr(x, y).statistic))
    if not values:
        return None
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values), "pairs": len(values)}


def aggregate_profiles(per_case: dict) -> dict:
    """{case: profile} -> mean profile, the per-case ones and their consistency."""
    rows = list(per_case.values())
    mean = [float(np.mean(col)) if (col := [r[i] for r in rows if r[i] is not None]) else None for i in range(len(rows[0]))]
    return {"mean": mean, "cases": per_case, "consistency": consistency(rows)}


def _interior(curve) -> float:
    return float(np.mean(np.asarray(curve)[1:-1, 0]))  # the audit's deletion/insertion score


def _similarity(rho: float) -> float:
    return abs(rho)  # a strongly negative correlation keeps the map's structure just as a positive one does


def case_metrics(run: Path, results: Path) -> dict:
    """{method id: {metric id: value}} of one audited run; a value a file lacks stays absent."""
    local = run / "audit.json"  # audit.py writes this next to a run; the sibling's audit keeps one file per test
    local = json.loads(local.read_text()) if local.exists() else None

    def load(name):
        if local is not None:
            return local.get(name.removesuffix(".json"), {})
        f = results / name
        return json.loads(f.read_text()).get(run.name, {}) if f.exists() else {}

    own = json.loads((run / "results.json").read_text())
    road, cams, layers = load("road.json"), load("cam_variants.json"), load("gradcam_layers.json")
    eg, dist = load("expected_gradients.json"), load("distance_baseline.json")
    curves, cascade = own.get("curves", {}), own.get("cascade", [])
    out = {}
    for mid, _, key in METHODS:
        v = {}
        if isinstance(road.get(key), dict):  # "random" holds a single MoRF score, not a gap
            v["road_gap"] = road[key]["gap"]
        source = {"seg_gradcam": layers.get("decoder.stages.1"), "layercam": cams.get(key), "hirescam": cams.get(key),
                  "expected_gradients": eg or None, "distance": dist or None}.get(mid)
        if source:
            v.update({m: source[m] for m in ("deletion", "insertion") if m in source})
            if source.get("cascade"):
                v["randomised"] = _similarity(source["cascade"][-1]["spearman"])
        elif mid in ("integrated_gradients", "occlusion") and mid in curves:
            v.update({m: _interior(curves[mid][m]) for m in ("deletion", "insertion")})
            if cascade and mid in cascade[-1]:
                v["randomised"] = _similarity(cascade[-1][mid]["spearman"])
        elif mid == "random":
            orders = [c for k, c in curves.items() if k.startswith("random_")]
            if orders:
                v.update({m: float(np.mean([_interior(c[m]) for c in orders])) for m in ("deletion", "insertion")})
        out[mid] = v
    return out


def statistics(per_case: dict[str, dict]) -> dict:
    """{case: case_metrics} -> per method and metric: per-case values, summary and difference to the baseline."""
    cases = sorted(per_case)
    table = {}
    for metric, _, better in METRICS:
        base = {c: per_case[c].get("distance", {}).get(metric) for c in cases}
        rows = {}
        for mid, _, _ in METHODS:
            values = {c: per_case[c].get(mid, {}).get(metric) for c in cases}
            have = [v for v in values.values() if v is not None]
            if not have:
                continue
            rows[mid] = {"values": values, **t_ci(have), "missing": [c for c in cases if values[c] is None]}
            if mid != "distance" and any(v is not None for v in base.values()):
                rows[mid]["vs_baseline"] = paired(values, base, cases, better)
        table[metric] = rows
    return {"cases": cases, "metrics": table}
