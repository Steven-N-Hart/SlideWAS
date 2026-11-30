"""The adjusted transcriptome scan: the proliferation index, ABSOLUTE purity, residuals and one gene's scan."""
import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x22_expression as x22
from slidewas.steps import x27_adjusted as x27


def test_proliferation_index_is_the_mean_z_of_the_index_genes():
    rng = np.random.default_rng(0)
    symbols = np.array([*x27.PROLIFERATION, "ESR1"])
    L = rng.normal(size=(len(symbols), 50))
    L[:, 3] = np.nan                                              # a patient without RNA-seq
    p = x27.proliferation_index(L, symbols)
    sub = L[:11]
    z = (sub - np.nanmean(sub, 1, keepdims=True)) / np.nanstd(sub, 1, keepdims=True)
    np.testing.assert_allclose(p[np.isfinite(p)], z.mean(0)[np.isfinite(p)])
    assert np.isnan(p[3])


def test_proliferation_index_refuses_a_missing_gene():
    with pytest.raises(ValueError):
        x27.proliferation_index(np.zeros((2, 5)), np.array(["BIRC5", "ESR1"]))


def test_read_purity_keeps_primary_tumours(tmp_path, monkeypatch):
    f = tmp_path / "abs.txt"
    pd.DataFrame({"array": ["TCGA-AA-0001-01", "TCGA-AA-0001-06", "TCGA-AA-0002-01", "TCGA-AA-0003-01"],
                  "purity": [0.6, 0.9, np.nan, 0.3]}).to_csv(f, sep="\t", index=False)
    monkeypatch.setattr(x27, "ABSOLUTE", f)
    p = x27.read_purity(np.array(["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003", "TCGA-AA-0004"]))
    assert p[0] == 0.6 and np.isnan(p[1]) and p[2] == 0.3 and np.isnan(p[3])


def test_residualize_removes_site_and_covariates():
    rng = np.random.default_rng(1)
    n = 300
    site = np.repeat(np.array(["A", "B", "C"]), n // 3)
    C = rng.normal(size=(n, 2))
    C[5, 1] = np.nan                                              # incomplete covariates: no residual
    offset = {"A": 0.0, "B": 2.0, "C": -1.0}
    own = rng.normal(size=n)
    g0 = 3 * C[:, 0] - 2 * np.nan_to_num(C[:, 1]) + np.vectorize(offset.get)(site) + own
    g1 = g0.copy()
    g1[10] = np.nan                                               # a gap: fitted on its own
    R = x27.residualize(np.vstack([g0, g1]), C, site)
    ok = np.isfinite(C).all(1)
    assert np.isnan(R[:, 5]).all() and np.isnan(R[1, 10])
    for g in (0, 1):
        m = np.isfinite(R[g])
        for j in range(2):
            assert abs(np.corrcoef(R[g, m], C[m, j])[0, 1]) < 1e-8
        for s in "ABC":
            assert abs(R[g, m & (site == s)].mean()) < 1e-8
        assert np.corrcoef(R[g, m], own[m])[0, 1] > 0.95
    assert ok.sum() == n - 1


def test_spearman_rows_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(2)
    L = rng.normal(size=(3, 40))
    v = L[0] + rng.normal(scale=0.5, size=40)
    v[0] = np.nan
    r = x27.spearman_rows(L, v)
    for g in range(3):
        assert r[g] == pytest.approx(spearmanr(L[g, 1:], v[1:])[0])


def test_one_gene_takes_the_number_of_nulls_and_its_own_stream(tmp_path):
    rng = np.random.default_rng(0)
    n, w = 150, 40
    site = np.repeat(np.array([f"S{i}" for i in range(5)]), n // 5)
    fold = np.repeat(np.arange(5), n // 5)
    H = rng.dirichlet(np.ones(w) * 0.3, size=n)
    H[H < 0.01] = 0
    y, *_ = x22.tertile_label(H[:, 0] + rng.normal(scale=0.02, size=n))
    t = x22.tested_mask("binary", pd.DataFrame({"y": y}), site)
    a = x22.one_gene(H, site, fold, y, t, "G_1", "test", tmp_path, n_null=x27.N_NULL_ADJ, stream=x27.STREAM)
    b = x22.one_gene(H, site, fold, y, t, "G_1", "test", tmp_path)
    assert len(a[1]) == x27.N_NULL_ADJ and len(b[1]) == x22.N_NULL_GENE
    assert [n["min_p"] for n in a[1]] != [n["min_p"] for n in b[1][:x27.N_NULL_ADJ]]   # a different stream
