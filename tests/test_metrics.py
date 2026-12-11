import numpy as np

from xai_ts.metrics import dice
from xai_ts.volume import crop, patch_around


def test_dice_identical_disjoint_and_empty():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    assert dice(np.zeros(3), np.zeros(3)) == 1.0


def test_dice_half_overlap():
    a = np.array([1, 1, 0, 0])
    b = np.array([0, 1, 1, 0])
    assert dice(a, b) == 0.5


def test_patch_around_stays_inside_when_volume_is_large_enough():
    sl = patch_around((100, 50), center=np.array([95, 2]), patch=(20, 10))
    assert sl == (slice(80, 100), slice(0, 10))


def test_patch_around_centres_when_volume_is_smaller_than_patch():
    (s,) = patch_around((6,), center=np.array([3]), patch=(10,))
    assert (s.start, s.stop) == (-2, 8)


def test_crop_pads_outside_with_fill_and_keeps_leading_axes():
    x = np.arange(6, dtype=float).reshape(1, 6)
    out = crop(x, (slice(-2, 8),), fill=-1)
    assert out.shape == (1, 10)
    assert out[0, :2].tolist() == [-1, -1] and out[0, 2:8].tolist() == list(range(6)) and out[0, -1] == -1
