"""X9: the exact permutation test (runs in the slidewas and the aim1 environments)."""
import numpy as np
import pytest


def _perm_toy():
    rng = np.random.default_rng(3)
    site = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1])        # site 2 has one class: no information
    X = rng.exponential(size=(9, 4))
    X[:, 3] = np.where(np.arange(9) < 4, 0.0, X[:, 3])  # zero in site 0: ties
    return X, y, site


def _arrangements(y, site):
    """Every distinct labelling with the same positives per site (each equally likely under the null)."""
    from itertools import combinations, product
    sites = np.unique(site)
    per = [list(combinations(np.flatnonzero(site == s), int(y[site == s].sum()))) for s in sites]
    for choice in product(*per):
        lab = np.zeros(len(y))
        for c in choice:
            lab[list(c)] = 1
        yield lab


def test_null_moments_match_enumeration():
    from slidewas.permtest import null_moments
    X, y, site = _perm_toy()
    T = np.array([lab @ X for lab in _arrangements(y, site)])
    E, sd = null_moments(X, y, site)
    assert np.allclose(E, T.mean(0)) and np.allclose(sd, T.std(0))


def test_site_ranks_and_stratified_difference():
    from slidewas.permtest import site_ranks, stratified_difference
    X, y, site = _perm_toy()
    R = site_ranks(X, site)
    assert np.allclose(R[:4, 3], 2.5 / 5)                # four ties in a site of 4
    assert np.allclose(np.sort(R[4:7, 0]) * 4, [1, 2, 3])
    d = stratified_difference(X, y, site)
    w0, w1 = 2 * 2 / 4, 1 * 2 / 3
    e0 = X[[0, 1]].mean(0) - X[[2, 3]].mean(0)
    e1 = X[4] - X[[5, 6]].mean(0)
    assert np.allclose(d, (w0 * e0 + w1 * e1) / (w0 + w1))


def test_perm_test_matches_exact_p():
    pytest.importorskip("torch")
    from slidewas.permtest import null_moments, p_values, perm_test
    X, y, site = _perm_toy()
    E, sd = null_moments(X, y, site)
    z_all = np.array([(lab @ X - E) / sd for lab in _arrangements(y, site)])
    z = (y @ X - E) / sd
    exact = (np.abs(z_all) >= np.abs(z) - 1e-9).mean(0)
    exact_max = (np.abs(z_all).max(1)[:, None] >= np.abs(z) - 1e-9).mean(0)
    exact_two = np.minimum(1, 2 * np.minimum((z_all >= z - 1e-9).mean(0), (z_all <= z + 1e-9).mean(0)))
    res = perm_test(X, y, site, B=40_000, seed=11, batch=5000)
    pv = p_values(res)
    assert np.allclose(res["z"], z)
    assert np.abs(pv["p"] - exact).max() < 0.015
    assert np.abs(pv["p_fwer"] - exact_max).max() < 0.015
    assert np.abs(pv["p_two"] - exact_two).max() < 0.03
    assert (pv["p_fwer"] >= pv["p"] - 1e-12).all()
    # the same seed gives the same draws
    assert (perm_test(X, y, site, B=1000, seed=11)["ge_abs"] == perm_test(X, y, site, B=1000, seed=11)["ge_abs"]).all()
    # without the draws' maxima: the same counts, no p_fwer
    lean = perm_test(X, y, site, B=40_000, seed=11, batch=5000, keep_max=False)
    assert lean["max_abs"] is None
    assert all((lean[k] == res[k]).all() for k in ("ge_abs", "ge", "le"))
    pl = p_values(lean)
    assert "p_fwer" not in pl and all(np.array_equal(pl[k], pv[k]) for k in ("p", "p_upper", "p_lower", "p_two"))
