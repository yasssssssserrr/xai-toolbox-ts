"""Input perturbations for the 'what does the model rely on' tests. Inputs are nnU-Net-normalised
CT patches (Z, Y, X); `hu_std` converts HU to normalised units."""
import numpy as np
from scipy.ndimage import distance_transform_edt, zoom

FILL = 0.0  # 0 after z-scoring = dataset mean intensity (about -50 HU); avoids artificial air edges


def keep_margin(x: np.ndarray, mask: np.ndarray, margin_vox: float) -> np.ndarray:
    """Keep voxels within `margin_vox` of `mask`, replace everything else with FILL."""
    out = x.copy()
    out[distance_transform_edt(~mask.astype(bool)) > margin_vox] = FILL
    return out


def remove_labels(x: np.ndarray, remove: np.ndarray) -> np.ndarray:
    """Replace the voxels of `remove` (e.g. other predicted structures) with FILL."""
    out = x.copy()
    out[remove.astype(bool)] = FILL
    return out


def add_noise(x: np.ndarray, sigma_hu: float, hu_std: float, seed: int) -> np.ndarray:
    return x + np.random.default_rng(seed).normal(0.0, sigma_hu / hu_std, x.shape).astype(x.dtype)


def shift_hu(x: np.ndarray, delta_hu: float, hu_std: float) -> np.ndarray:
    return x + np.float32(delta_hu / hu_std)


def lower_resolution(x: np.ndarray, factor: int) -> np.ndarray:
    """Downsample by `factor` (linear) and upsample back to the original grid."""
    small = zoom(x, 1 / factor, order=1)
    back = zoom(small, np.array(x.shape) / np.array(small.shape), order=1)
    return back[tuple(slice(0, n) for n in x.shape)].astype(x.dtype)
