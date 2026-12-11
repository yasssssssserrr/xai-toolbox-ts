"""Patch cropping helpers (numpy only, so they can be tested without the model)."""
import numpy as np


def patch_around(shape: tuple[int, ...], center: np.ndarray, patch: tuple[int, ...]) -> tuple[slice, ...]:
    """Slices of a patch of size `patch` centred on `center`, shifted to stay inside `shape` where possible."""
    out = []
    for n, c, k in zip(shape, center, patch):
        start = int(round(c)) - k // 2
        start = max(0, min(start, n - k)) if n >= k else (n - k) // 2
        out.append(slice(start, start + k))
    return tuple(out)


def crop(arr: np.ndarray, sl: tuple[slice, ...], fill: float = 0.0) -> np.ndarray:
    """Crop the last len(sl) axes with slices that may extend past the border (padding with `fill`)."""
    lead = arr.ndim - len(sl)
    pad, src = [(0, 0)] * lead, [slice(None)] * lead
    for n, s in zip(arr.shape[lead:], sl):
        pad.append((max(0, -s.start), max(0, s.stop - n)))
        src.append(slice(max(0, s.start), min(n, s.stop)))
    return np.pad(arr[tuple(src)], pad, constant_values=fill)
