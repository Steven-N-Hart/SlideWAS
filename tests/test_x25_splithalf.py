"""Cross-trait concordance on disjoint halves: the split, the z, and the correlation of two traits' z."""
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest

from slidewas import spa
from slidewas.steps import x25_splithalf as x25


def toy(n_sites=4, per_site=9, strings=40, seed=0):
    rng = np.random.default_rng(seed)
    site = np.repeat([f"s{i}" for i in range(n_sites)], per_site)
    H = rng.random((len(site), strings)) * (rng.random((len(site), strings)) < 0.4)      # zero for most patients
    return rng, site, H


def test_halves_are_disjoint_complete_and_balanced_within_site():
    site = np.array(["a"] * 7 + ["b"] * 4 + ["c"] * 1 + ["d"] * 10)
    a = x25.halves(site, np.random.default_rng(1))
    assert a.dtype == bool and len(a) == len(site)                 # one flag per patient: A or B, never both
    for s in np.unique(site):
        m = site == s
        assert abs(int(a[m].sum()) - int((~a[m]).sum())) <= 1
    assert a.sum() + (~a).sum() == len(site)
    assert (x25.halves(site, np.random.default_rng(1)) == a).all()             # the seed fixes the split
    draws = {x25.halves(site, np.random.default_rng(k)).tobytes() for k in range(20)}
    assert len(draws) > 1
    odd = np.mean([x25.halves(np.array(["c"]), np.random.default_rng(k))[0] for k in range(400)])
    assert 0.4 < odd < 0.6                                                     # the odd patient goes to either half


def test_sparse_perm_z_is_spa_perm_z():
    rng, site, H = toy()
    r = rng.normal(size=len(site))
    Hs, Hs2 = x25.sparse_shares(H)
    T, sd = x25.perm_z(Hs, Hs2, r, site)
    T0, sd0 = spa.perm_z(H, r, site)
    assert np.allclose(T, T0, rtol=1e-12, atol=1e-12) and np.allclose(sd, sd0, rtol=1e-10, atol=1e-12)
    rows = np.array([0, 3, 4, 9, 10, 17, 30, 31, 35])                        # a subset, with a site of one patient
    T, sd = x25.perm_z(Hs[rows], Hs2[rows], r[rows], site[rows])
    T0, sd0 = spa.perm_z(H[rows], r[rows], site[rows])
    assert np.allclose(T, T0, rtol=1e-12, atol=1e-12) and np.allclose(sd, sd0, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_trait_z_is_t_over_its_sd_under_every_permutation_within_site(kind):
    rng = np.random.default_rng(3)
    site = np.array(["a"] * 4 + ["b"] * 4)
    H = rng.random((8, 5)) * (rng.random((8, 5)) < 0.7)
    y = np.array([1, 0, 0, 1, 0, 1, 1, 1.0]) if kind == "binary" else rng.normal(size=8)
    Hs, Hs2 = x25.sparse_shares(H)
    z, n = x25.trait_z(Hs, Hs2, kind, pd.DataFrame({"y": y}), site, np.ones(8, dtype=bool), 1)
    assert n == 8
    r = spa.residuals(kind, site, y=y)
    T = np.array([np.r_[r[:4][list(p)], r[4:][list(q)]] @ H                  # all 4! x 4! permutations within site
                  for p, q in product(permutations(range(4)), repeat=2)])
    assert np.allclose(T.mean(0), 0, atol=1e-12)
    expect = (r @ H) / np.sqrt((T ** 2).mean(0))
    ok = np.isfinite(z)
    assert ok.sum() >= 3 and np.allclose(z[ok], expect[ok], rtol=1e-10)


def test_trait_z_keeps_the_informative_sites_of_the_half_and_the_floor():
    rng, site, H = toy(n_sites=4, per_site=8)
    i = np.arange(len(site))
    y = ((i // 2) % 2).astype(float)                                           # both classes among the even patients
    y[site == "s2"] = 1.0                                                      # one class only: the site cannot inform
    y[site == "s3"] = i[site == "s3"] % 2                                      # two classes, but one in the half
    y[0] = np.nan                                                              # an unlabelled patient
    keep = i % 2 == 0
    Hs, Hs2 = x25.sparse_shares(H)
    z, n = x25.trait_z(Hs, Hs2, "binary", pd.DataFrame({"y": y}), site, keep, 3)
    rows = np.flatnonzero(keep & np.isfinite(y) & np.isin(site, ["s0", "s1"]))
    assert n == len(rows) == 7
    assert x25.trait_z(Hs, Hs2, "binary", pd.DataFrame({"y": y}), site, np.ones(len(site), dtype=bool), 3)[1] == 23
    carriers = (H[rows] > 0).sum(0)
    assert not np.isfinite(z[carriers < 3]).any() and np.isfinite(z[carriers >= 3]).any()
    T, sd = spa.perm_z(H[rows], spa.residual_binary(y[rows], site[rows]), site[rows])
    ok = np.isfinite(z)
    assert np.allclose(z[ok], T[ok] / sd[ok])
    none, n0 = x25.trait_z(Hs, Hs2, "binary", pd.DataFrame({"y": np.full(len(site), np.nan)}), site, keep, 3)
    assert n0 == 0 and not np.isfinite(none).any()


def test_rho_uses_the_strings_tested_in_both():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=5000), rng.normal(size=5000)
    r, n = x25.rho(x, y)
    assert n == 5000 and abs(r) < 0.05                                         # independent z: about 0
    assert x25.rho(x, np.exp(x))[0] == pytest.approx(1.0)                      # Spearman: any increasing map
    x2 = x.copy()
    x2[:1000] = np.nan                                                         # not tested for the first trait
    y2 = np.exp(x)
    y2[500:1500] = np.nan                                                      # nor these for the second
    r, n = x25.rho(x2, y2)
    assert n == 3500 and r == pytest.approx(1.0)
    r, n = x25.rho(x2[:1020], y2[:1020])                                       # too few strings in both
    assert np.isnan(r) and n == 0
    r, n = x25.rho(x[:20], y[:20])
    assert np.isnan(r) and n == 20


def test_ranks_are_scipy_ranks_with_and_without_ties():
    from scipy.stats import rankdata
    rng = np.random.default_rng(8)
    v = rng.normal(size=500)
    assert np.array_equal(x25.ranks(v), rankdata(v))
    t = np.round(v, 1)                                                         # many ties
    assert np.array_equal(x25.ranks(t), rankdata(t))
    from scipy.stats import spearmanr
    w = np.round(v + rng.normal(size=500), 1)
    assert x25.rho(t, w)[0] == pytest.approx(spearmanr(t, w)[0], abs=1e-12)


def test_cross_rho_averages_the_two_directions():
    rng = np.random.default_rng(6)
    s = rng.normal(size=4000)                                                  # a signal the two traits share
    za = np.stack([s + rng.normal(size=4000), s + rng.normal(size=4000)])
    zb = np.stack([-s + rng.normal(size=4000), -s + rng.normal(size=4000)])
    r, n = x25.cross_rho(za, zb)
    assert n == 4000 and -0.6 < r < -0.4
    one = (x25.rho(za[0], zb[1])[0] + x25.rho(za[1], zb[0])[0]) / 2
    assert r == pytest.approx(one)
    noise = rng.normal(size=(2, 4000))
    assert abs(x25.cross_rho(noise, rng.normal(size=(2, 4000)))[0]) < 0.05
    zb[0] = np.nan                                                             # one direction has no string in both
    r, n = x25.cross_rho(za, zb)
    assert r == pytest.approx(x25.rho(za[0], zb[1])[0]) and n == 2000
    zb[1] = np.nan
    assert np.isnan(x25.cross_rho(za, zb)[0])


def test_without_signal_the_same_patients_follow_the_labels_and_disjoint_halves_do_not():
    """The reason for the step: two correlated labels on strings that carry nothing."""
    rng = np.random.default_rng(7)
    site = np.repeat([f"s{i}" for i in range(6)], 60)
    H = rng.random((len(site), 3000)) * (rng.random((len(site), 3000)) < 0.3)
    a = rng.normal(size=len(site))
    b = 0.8 * a + 0.6 * rng.normal(size=len(site))                             # correlation 0.8
    Hs, Hs2 = x25.sparse_shares(H)
    la, lb = pd.DataFrame({"y": a}), pd.DataFrame({"y": b})
    everyone = np.ones(len(site), dtype=bool)
    same = x25.rho(x25.trait_z(Hs, Hs2, "continuous", la, site, everyone, 20)[0],
                   x25.trait_z(Hs, Hs2, "continuous", lb, site, everyone, 20)[0])[0]
    assert 0.7 < same < 0.9
    half = x25.halves(site, rng)
    za = np.stack([x25.trait_z(Hs, Hs2, "continuous", la, site, h, 10)[0] for h in (half, ~half)])
    zb = np.stack([x25.trait_z(Hs, Hs2, "continuous", lb, site, h, 10)[0] for h in (half, ~half)])
    assert abs(x25.cross_rho(za, zb)[0]) < 0.06


def test_association_and_mean_over_splits():
    x = np.array([-1.0, 0.0, 1.0, 2.0, np.nan])
    s = x25.association(x, 2 * x)
    assert s["pairs"] == 4 and s["spearman"] == pytest.approx(1) and s["slope_through_origin"] == pytest.approx(2)
    assert x25.association(x[:2], x[:2])["spearman"] is None
    a = np.array([[1.0, np.nan, np.nan], [3.0, 2.0, np.nan]])
    mean, sd = x25.nanmean_sd(a)
    assert mean[0] == 2 and mean[1] == 2 and np.isnan(mean[2])
    assert sd[0] == pytest.approx(np.sqrt(2)) and np.isnan(sd[1]) and np.isnan(sd[2])
