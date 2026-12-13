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
    """SSIM of absolute attributions, each clipped at its 99.5th percentile and scaled to [0, 1].
    Clipping matters: heavy-tailed maps scaled by their max are ~0 almost everywhere, which makes SSIM high
    for any pair of maps."""
    def scale(m: np.ndarray) -> np.ndarray:
        m = np.abs(m).astype(np.float64)
        top = np.percentile(m, 99.5)
        return np.clip(m / top, 0, 1) if top > 0 else m
    return float(structural_similarity(scale(a), scale(b), data_range=1.0))


def importance_order(attr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flat voxel indices, most important (largest attribution) first; ties broken at random, so the
    zeros of a sparse map (e.g. outside the occlusion box) are not removed in raster order."""
    a = attr.ravel()
    return np.lexsort((rng.random(a.size), -a))


def perturbation_curve(
    x: np.ndarray, order: np.ndarray, fractions: np.ndarray, score: Callable[[np.ndarray], float | tuple],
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

