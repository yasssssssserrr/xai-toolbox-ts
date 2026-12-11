import numpy as np
import pytest

from xai_ts.metrics import dice, importance_order, perturbation_curve, rank_corr, ssim
from xai_ts.volume import crop, patch_around


def test_dice_identical_disjoint_and_empty():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    assert dice(np.zeros(3), np.zeros(3)) == 1.0


def test_dice_half_overlap():
    assert dice(np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0])) == 0.5


def test_rank_corr_ignores_sign_and_detects_shuffling():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 8, 8))
    assert rank_corr(a, -a) == pytest.approx(1.0)
    assert abs(rank_corr(a, rng.permutation(a.ravel()).reshape(a.shape))) < 0.1


def test_ssim_identical_is_one_and_constant_map_is_safe():
    a = np.random.default_rng(1).random((16, 16, 16))
    assert ssim(a, a) == pytest.approx(1.0)
    assert ssim(np.zeros_like(a), np.zeros_like(a)) == pytest.approx(1.0)


def test_importance_order_puts_largest_first():
    assert importance_order(np.array([[0.1, 3.0], [-5.0, 2.0]]), np.random.default_rng(0)).tolist() == [1, 3, 0, 2]


def test_importance_order_breaks_ties_randomly():
    zeros = np.zeros(1000)
    zeros[0] = 1.0
    order = importance_order(zeros, np.random.default_rng(0))
    assert order[0] == 0
    assert not np.array_equal(order[1:20], np.arange(1, 20))  # not raster order


def test_ssim_is_low_for_a_shuffled_heavy_tailed_map():
    rng = np.random.default_rng(3)
    a = rng.standard_cauchy((24, 24, 24))
    assert ssim(a, rng.permutation(a.ravel()).reshape(a.shape)) < 0.3


def test_deletion_curve_drops_faster_for_true_order_than_reverse():
    # score = sum of the image; the "true" explanation is the image itself
    x = np.random.default_rng(2).random((6, 6, 6))
    fr = np.linspace(0, 1, 11)
    rng = np.random.default_rng(0)
    good = perturbation_curve(x, importance_order(x, rng), fr, np.sum, "deletion")
    bad = perturbation_curve(x, importance_order(-x, rng), fr, np.sum, "deletion")
    assert good[0] == pytest.approx(x.sum()) and good[-1] == 0.0
    assert good.mean() < bad.mean()


def test_insertion_curve_is_mirror_of_deletion():
    x = np.arange(10.0)
    fr = np.array([0.0, 0.3, 1.0])
    order = importance_order(x, np.random.default_rng(0))
    ins = perturbation_curve(x, order, fr, np.sum, "insertion")
    assert ins.tolist() == [0.0, 9 + 8 + 7, 45.0]
    with pytest.raises(ValueError):
        perturbation_curve(x, order, fr, np.sum, "other")


def test_patch_around_stays_inside_when_volume_is_large_enough():
    assert patch_around((100, 50), center=np.array([95, 2]), patch=(20, 10)) == (slice(80, 100), slice(0, 10))


def test_patch_around_centres_when_volume_is_smaller_than_patch():
    (s,) = patch_around((6,), center=np.array([3]), patch=(10,))
    assert (s.start, s.stop) == (-2, 8)


def test_crop_pads_outside_with_fill_and_keeps_leading_axes():
    out = crop(np.arange(6, dtype=float).reshape(1, 6), (slice(-2, 8),), fill=-1)
    assert out.shape == (1, 10)
    assert out[0, :2].tolist() == [-1, -1] and out[0, 2:8].tolist() == list(range(6)) and out[0, -1] == -1
