import numpy as np

from xai_ts.context import FILL, add_noise, keep_margin, lower_resolution, remove_labels, shift_hu


def test_keep_margin_keeps_mask_and_margin_only():
    x = np.ones((1, 1, 10), np.float32)
    m = np.zeros_like(x, bool)
    m[0, 0, 4] = True
    out = keep_margin(x, m, margin_vox=1)
    assert out[0, 0].tolist() == [FILL] * 3 + [1, 1, 1] + [FILL] * 4
    assert x.sum() == 10  # input untouched


def test_remove_labels_and_shift():
    x = np.zeros((2, 2), np.float32)
    assert remove_labels(x + 5, np.eye(2)).tolist() == [[FILL, 5], [5, FILL]]
    assert np.allclose(shift_hu(x, 100, hu_std=50), 2.0)


def test_noise_is_seeded_and_scaled():
    x = np.zeros((64, 64, 64), np.float32)
    a, b = add_noise(x, 100, 50, seed=0), add_noise(x, 100, 50, seed=0)
    assert np.array_equal(a, b) and abs(a.std() - 2.0) < 0.02


def test_lower_resolution_keeps_shape_and_smooths():
    x = np.zeros((8, 8, 8), np.float32)
    x[::2] = 1
    out = lower_resolution(x, 2)
    assert out.shape == x.shape and out.std() < x.std()
