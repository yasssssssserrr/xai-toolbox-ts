"""Noisy linear imputation (ROAD, Rong et al. 2022) in 3D: removed voxels are replaced by a harmonic
interpolation of the kept voxels (Jacobi iterations of the 6-neighbour mean, kept voxels fixed) plus
Gaussian noise, so perturbed inputs stay close to natural CT texture instead of a flat fill value."""
import numpy as np
import torch
import torch.nn.functional as F

# shortcut: Jacobi iterations spread information about sqrt(iters) voxels per run; the initial guess
# (normalised box blur of the kept voxels) carries it further across large holes. Upgrade to multigrid
# or a sparse solver if exact interpolation over wide holes matters.
ITERS = 200


def _neighbour_kernel(device) -> torch.Tensor:
    w = torch.zeros(1, 1, 3, 3, 3, device=device)
    for idx in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        w[0, 0, idx[0], idx[1], idx[2]] = 1 / 6
    return w


def neighbour_residual_sd(x: np.ndarray) -> float:
    """Noise level for `impute`: sd of x minus the mean of its 6 neighbours (replicate padding)."""
    t = torch.from_numpy(x)[None, None].float()
    res = t - F.conv3d(F.pad(t, (1,) * 6, mode="replicate"), _neighbour_kernel("cpu"))
    return float(res.std())


@torch.no_grad()
def impute(x: np.ndarray, known: np.ndarray, noise_sd: float, seed: int, device: str = "cpu", iters: int = ITERS) -> np.ndarray:
    """Return x with every voxel where `known` is False replaced by interpolation + N(0, noise_sd)."""
    xt, k = (torch.from_numpy(a)[None, None].to(device) for a in (x.astype(np.float32), known.astype(np.float32)))
    if not known.any():
        v = torch.zeros_like(xt)
    else:
        num, den = xt * k, k.clone()
        ks = 9 if min(x.shape) >= 9 else 3
        for _ in range(2):  # two box passes of width 9 ~ a triangle filter
            num, den = (F.avg_pool3d(a, ks, 1, ks // 2, count_include_pad=False) for a in (num, den))
        v = torch.where(den > 1e-4, num / den.clamp_min(1e-4), (xt * k).sum() / k.sum())
        v = k * xt + (1 - k) * v
        w = _neighbour_kernel(device)
        for _ in range(iters):
            v = k * xt + (1 - k) * F.conv3d(F.pad(v, (1,) * 6, mode="replicate"), w)
    noise = torch.from_numpy(np.random.default_rng(seed).standard_normal(x.shape).astype(np.float32))[None, None].to(device)
    return (v + (1 - k) * noise_sd * noise)[0, 0].cpu().numpy()


def road_curve(x: np.ndarray, order: np.ndarray, fractions, score, noise_sd: float, seed: int, device: str = "cpu") -> np.ndarray:
    """score(x with the first k voxels of `order` imputed) for k = fraction * n voxels. Use order for
    MoRF (most relevant first) and the reversed order for LeRF (least relevant first)."""
    out = []
    for f in fractions:
        known = np.ones(x.size, bool)
        known[order[: int(round(f * x.size))]] = False
        out.append(score(impute(x, known.reshape(x.shape), noise_sd, seed, device)))
    return np.asarray(out, dtype=np.float64)
