import numpy as np

from xai_ts.impute import impute, neighbour_residual_sd, road_curve


def ramp(n=12):
    return np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None], (n, n, n)).copy()


def test_kept_voxels_are_unchanged_and_hole_stays_in_range():
    x = np.random.default_rng(0).normal(size=(10, 10, 10)).astype(np.float32)
    known = np.ones(x.shape, bool)
    known[3:7, 3:7, 3:7] = False
    out = impute(x, known, noise_sd=0.0, seed=0)
    np.testing.assert_array_equal(out[known], x[known])
    assert x[known].min() - 1e-4 <= out[~known].min() and out[~known].max() <= x[known].max() + 1e-4


def test_hole_between_two_slabs_is_linearly_interpolated():
    x, known = ramp(), np.ones((12,) * 3, bool)
    known[4:8] = False
    np.testing.assert_allclose(impute(x, known, 0.0, 0, iters=1500)[4:8], x[4:8], atol=0.05)


def test_noise_is_seeded_and_only_added_to_removed_voxels():
    x, known = ramp(), np.ones((12,) * 3, bool)
    known[4:8] = False
    a, b, c = (impute(x, known, 1.0, s) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_array_equal(a[known], x[known])


def test_nothing_kept_gives_pure_noise_and_nothing_removed_is_identity():
    x = ramp()
    assert abs(impute(x, np.zeros(x.shape, bool), 1.0, 0).mean()) < 0.2
    np.testing.assert_array_equal(impute(x, np.ones(x.shape, bool), 1.0, 0), x)


def test_neighbour_residual_sd_of_a_ramp_is_small_and_of_noise_is_not():
    assert neighbour_residual_sd(ramp()) < 0.5
    assert neighbour_residual_sd(np.random.default_rng(0).normal(size=(12,) * 3).astype(np.float32)) > 0.9


def test_road_curve_removes_voxels_in_the_given_order():
    x = ramp(8)
    order = np.argsort(-x.ravel(), kind="stable")  # highest values first
    curve = road_curve(x, order, [0.0, 0.5], lambda xp: float(xp.max()), noise_sd=0.0, seed=0)
    assert curve[0] == x.max() and curve[1] < curve[0]
