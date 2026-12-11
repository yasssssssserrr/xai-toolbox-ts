"""Shared helpers for the follow-up experiments (cam_variants, expected_gradients, road, semantic_occlusion)."""
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr

import run_case as rc
from xai_ts.metrics import importance_order, perturbation_curve
from xai_ts.model import CLASS_IDS
from xai_ts import context as ctx

RUNS = Path("runs")
OUT = Path("results")


def pairs() -> list[Path]:
    return sorted(q.parent for q in RUNS.glob("s*_*/maps.npz"))


def load_pair(run: Path) -> tuple[dict, dict, int, np.ndarray]:
    z, r = np.load(run / "maps.npz"), json.loads((run / "results.json").read_text())
    return {k: z[k] for k in z.files if not k.startswith("cascade/")}, r, CLASS_IDS[r["organ"]], z["x"]


def prob_scorer(net: torch.nn.Module, c: int, mask: np.ndarray) -> Callable[[np.ndarray], tuple[float, float]]:
    """Mean predicted probability of class c over the fixed mask (softmax on the GPU); same value as run_case."""
    m = torch.from_numpy(mask).to(rc.DEVICE)

    @torch.no_grad()
    def score(xp: np.ndarray) -> tuple[float, float]:
        lg = net(torch.from_numpy(xp)[None, None].to(rc.DEVICE))[0]
        return float(torch.exp(lg[c] - torch.logsumexp(lg, 0))[m].mean()), 0.0

    return score


def interior(curve) -> float:
    return float(np.mean(np.asarray(curve)[1:-1, 0]))


def random_interior(r: dict) -> dict[str, list[float]]:
    """Interior-step means of the 5 saved random-order curves."""
    return {m: [interior(v[m]) for k, v in r["curves"].items() if k.startswith("random_")] for m in ("deletion", "insertion")}


def faithfulness(x: np.ndarray, amap: np.ndarray, score, rnd: dict, seed: int) -> dict:
    """Mean-fill deletion/insertion of one map and whether it beats every saved random order."""
    order = importance_order(amap, np.random.default_rng(seed))
    d = {m: interior(perturbation_curve(x, order, rc.FRACTIONS, score, m, ctx.FILL)) for m in ("deletion", "insertion")}
    return {**d, "del_beats_all_random": d["deletion"] < min(rnd["deletion"]), "ins_beats_all_random": d["insertion"] > max(rnd["insertion"])}


def location(amap: np.ndarray, mask: np.ndarray) -> dict:
    """Where the map's top 1% voxels lie, and its rank correlation with the organ's masked logit map is added by callers."""
    top = np.argsort(-amap.ravel())[: amap.size // 100]
    return {"top1pct_in_organ": float(mask.ravel()[top].mean()),
            "top1pct_within_15mm": float(binary_dilation(mask, iterations=5).ravel()[top].mean())}


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a.ravel(), b.ravel()).statistic)
