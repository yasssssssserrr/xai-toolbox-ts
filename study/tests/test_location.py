import numpy as np

from xai_ts.location import location_share, matched_null, residual_correlation, shells, signed_distance
from xai_ts.metrics import importance_order


def blob():
    m = np.zeros((20, 20, 20), bool)
    m[8:12, 8:12, 8:12] = True
    return m


def test_signed_distance_is_negative_inside_and_positive_outside():
    m = blob()
    sd = signed_distance(m)
    assert (sd[m] < 0).all() and (sd[~m] > 0).all()


def test_null_is_a_permutation_with_the_same_shell_at_every_position():
    m = blob()
    sh = shells(signed_distance(m))
    order = importance_order(np.random.default_rng(0).normal(size=m.size), np.random.default_rng(1))
    null = matched_null(order, sh, np.random.default_rng(2))
    assert np.array_equal(np.sort(null), np.arange(m.size))
    assert np.array_equal(sh[null], sh[order])
    assert not np.array_equal(null, order)


def test_null_is_seeded():
    m = blob()
    sh = shells(signed_distance(m))
    order = np.random.default_rng(0).permutation(m.size)
    a, b, c = (matched_null(order, sh, np.random.default_rng(s)) for s in (5, 5, 6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_a_map_that_is_a_function_of_the_shell_is_all_location():
    m = blob()
    sh = shells(signed_distance(m))
    assert location_share(-sh.astype(float), sh) > 0.999
    assert location_share(np.random.default_rng(0).normal(size=m.shape), sh) < 0.05


def test_residual_correlation_ignores_location_and_sees_shared_structure():
    m = blob()
    sh = shells(signed_distance(m))
    loc, noise = sh.astype(float) * 100, np.random.default_rng(0).normal(size=m.size)
    a, b = loc + noise, loc + 2 * noise + 0.1
    c = loc + np.random.default_rng(1).normal(size=m.size)
    assert residual_correlation(a, b, sh) > 0.9 and abs(residual_correlation(a, c, sh)) < 0.1
    assert residual_correlation(loc, loc * 2, sh) == 0.0  # pure location has no residual
