"""X30: the HPL pieces (graph edges, majority assignment, institution presence, centred log-ratio, Spearman, BH)."""
import numpy as np
import pytest
from scipy import stats as st

from slidewas.steps import x30_hpl as x30


def test_knn_edges_are_undirected_unique_and_drop_self():
    nbr = np.array([[0, 1, 2], [1, 0, 2], [2, 0, -1]])
    e = x30.knn_edges(nbr)
    assert e.tolist() == [[0, 1], [0, 2], [1, 2]]


def test_majority_takes_the_commonest_label_and_breaks_ties_low():
    labels = np.array([0, 1, 1, 2, 2])
    nbr = np.array([[1, 2, 0], [3, 4, 1], [0, 3, 1]])
    np.testing.assert_array_equal(x30.majority(labels, nbr, 3), [1, 2, 0])


def test_institution_presence_follows_hpl_equation_5():
    labels = np.array([0, 0, 0, 1])
    site = np.array(["a", "b", "b", "a"])
    # cluster 0: size 3/4, 2 of 2 sites; cluster 1: size 1/4, 1 of 2 sites
    assert x30.institution_presence(labels, site) == pytest.approx((0.75 * 1 + 0.25 * 0.5) / 2)


def test_clr_rows_sum_to_zero_and_zeros_are_replaced():
    H = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    L = x30.clr(H)
    np.testing.assert_allclose(L.sum(1), 0, atol=1e-12)
    d = 1 / 9
    r0 = np.array([0.5 * (1 - d), 0.5 * (1 - d), d])
    np.testing.assert_allclose(L[0], np.log(r0) - np.log(r0).mean())


def test_spearman_cols_matches_scipy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    X[:, 2] = np.round(X[:, 2])                      # ties
    y = rng.integers(0, 2, 60).astype(float)
    rho, p = x30.spearman_cols(X, y)
    for j in range(4):
        ref = st.spearmanr(X[:, j], y)
        assert rho[j] == pytest.approx(ref.statistic)
        assert p[j] == pytest.approx(ref.pvalue)


def test_bh_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(1).uniform(size=200) ** 3
    np.testing.assert_array_equal(x30.bh(p), multipletests(p, 0.05, "fdr_bh")[0])
    assert not x30.bh(np.array([])).any()
