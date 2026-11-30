"""X11: agreement within patients and the partial R² of site."""
import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr


def _toy():
    rng = np.random.default_rng(5)
    g = rng.integers(0, 6, 400)
    a = rng.normal(size=400)
    b = 0.5 * a + rng.normal(size=400)
    b[::7] = np.round(b[::7])                      # some ties
    a[g == 5] = 1.0                                # a group with no spread
    return a, np.round(b, 1), g


def test_group_ranks_match_rankdata():
    from slidewas.agree import group_ranks
    a, b, g = _toy()
    r = group_ranks(b, g)
    for k in range(6):
        assert np.allclose(r[g == k], rankdata(b[g == k]))


def test_group_pearson_of_ranks_is_spearman():
    from slidewas.agree import group_pearson, group_ranks
    a, b, g = _toy()
    rho = group_pearson(group_ranks(a, g), group_ranks(b, g), g, 7)
    for k in range(5):
        assert rho[k] == pytest.approx(spearmanr(a[g == k], b[g == k])[0], abs=1e-12)
    assert np.isnan(rho[5]) and np.isnan(rho[6])   # no spread; empty group


def test_top_share():
    from slidewas.agree import group_ranks, top_share
    g = np.repeat([0, 1], 20)
    a = np.r_[np.arange(20), np.arange(20)].astype(float)
    b = np.r_[np.arange(20), -np.arange(20)].astype(float)
    s = top_share(group_ranks(a, g), group_ranks(b, g), g, 2)
    assert s[0] == 1.0 and s[1] == 0.0


def test_partial_r2_site():
    from slidewas.agree import partial_r2_site
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    site = rng.integers(0, 4, 300)
    assert partial_r2_site(y + 0.01 * rng.normal(size=300), y, site) < 0.05
    assert partial_r2_site(site + 0.01 * rng.normal(size=300), y, site) > 0.9
    import statsmodels.api as sm
    from scipy.stats import rankdata
    s = rng.normal(size=300) + 0.3 * site
    r = rankdata(s)
    full = sm.OLS(r, sm.add_constant(np.column_stack([y, np.eye(4)[site][:, 1:]]))).fit().ssr
    base = sm.OLS(r, sm.add_constant(y.astype(float))).fit().ssr
    assert partial_r2_site(s, y, site) == pytest.approx((base - full) / base, rel=1e-10)
