"""Separating location from explanation: signed distance to the organ, fixed distance shells, and an
ordering that keeps a map's shell profile but is random within each shell (the location-matched null)."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata

# shell edges in voxels (3 mm), fixed before any result was seen: 1-voxel shells from -10 to +20, then wide ones
EDGES = [*range(-10, 21), 30, 45, 60]


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Voxels from the organ surface: positive outside (>= 1), negative inside (<= -1)."""
    return distance_transform_edt(~mask) - distance_transform_edt(mask)


def shells(sd: np.ndarray) -> np.ndarray:
    """Shell index of every voxel (flat int array)."""
    return np.digitize(sd.ravel(), EDGES)


def matched_null(order: np.ndarray, shell: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Full ordering whose i-th voxel is drawn at random, without replacement, from the shell of the i-th voxel
    of `order`: every prefix has the same shell histogram as the same prefix of `order`."""
    s_at = shell[order]
    perm = rng.permutation(order.size)  # random order of voxels, then grouped by shell (stable)
    by_shell = perm[np.argsort(shell[perm], kind="stable")]
    null = np.empty_like(order)
    null[np.argsort(s_at, kind="stable")] = by_shell
    return null


def location_share(amap: np.ndarray, shell: np.ndarray) -> float:
    """Share of the variance of the map's ranks that lies between shells (eta squared)."""
    r = rankdata(amap.ravel())
    total = ((r - r.mean()) ** 2).sum()
    means = np.bincount(shell, weights=r) / np.maximum(np.bincount(shell), 1)
    return float((np.bincount(shell) * (means - r.mean()) ** 2).sum() / total)


def within_shell_residual(amap: np.ndarray, shell: np.ndarray) -> np.ndarray:
    """Rank of each voxel minus the mean rank of its shell."""
    r = rankdata(amap.ravel())
    return r - (np.bincount(shell, weights=r) / np.maximum(np.bincount(shell), 1))[shell]


def residual_correlation(a: np.ndarray, b: np.ndarray, shell: np.ndarray) -> float:
    """Correlation of two maps after removing what the shells explain (0 if either has no residual)."""
    ra, rb = within_shell_residual(a, shell), within_shell_residual(b, shell)
    d = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0
