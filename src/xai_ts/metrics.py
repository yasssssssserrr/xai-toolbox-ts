"""Metric helpers (numpy/scipy only), unit-tested on synthetic arrays."""
from collections.abc import Callable

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two boolean masks; 1.0 when both are empty."""
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of absolute attributions (sign is ignored, as in Adebayo et al. 2018)."""
    r = spearmanr(np.abs(a).ravel(), np.abs(b).ravel()).statistic
    return 0.0 if np.isnan(r) else float(r)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of absolute attributions, each scaled to [0, 1] (works for 2D and 3D)."""
    def scale(m: np.ndarray) -> np.ndarray:
        m = np.abs(m).astype(np.float64)
        return m / m.max() if m.max() > 0 else m
    return float(structural_similarity(scale(a), scale(b), data_range=1.0))


def importance_order(attr: np.ndarray) -> np.ndarray:
    """Flat voxel indices, most important (largest positive attribution) first; ties broken by index."""
    return np.argsort(-attr.ravel(), kind="stable")


def perturbation_curve(
    x: np.ndarray, order: np.ndarray, fractions: np.ndarray, score: Callable[[np.ndarray], float],
    mode: str, fill: float = 0.0,
) -> np.ndarray:
    """Deletion: replace the first k voxels of `order` with `fill`. Insertion: start from all `fill`
    and restore the first k voxels. Returns score(x_k) for k = fraction * n_voxels."""
    if mode not in ("deletion", "insertion"):
        raise ValueError(mode)
    flat = x.ravel()
    out = []
    for f in fractions:
        k = int(round(f * flat.size))
        if mode == "deletion":
            xk = flat.copy()
            xk[order[:k]] = fill
        else:
            xk = np.full_like(flat, fill)
            xk[order[:k]] = flat[order[:k]]
        out.append(score(xk.reshape(x.shape)))
    return np.asarray(out, dtype=np.float64)


def auc(fractions: np.ndarray, values: np.ndarray) -> float:
    """Area under a curve sampled at `fractions` (trapezoid rule)."""
    return float(np.trapezoid(values, fractions))
