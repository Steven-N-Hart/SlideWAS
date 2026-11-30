import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from slidewas.stats import bh_reject, logistic_scan, permute_within
from slidewas.words import disagreeing, keep_mask, remap_table, share_table, tile_words


def test_logistic_scan_matches_statsmodels():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    X = np.abs(rng.normal(0, 1e-3, (n, 5))) * (rng.random((n, 5)) < 0.3)
    X[:, 0] += 2e-4 * y  # one column with signal
    slope, p, conv = logistic_scan(X, y)
    assert conv.all()
    for j in range(5):
        fit = sm.Logit(y, sm.add_constant(X[:, j])).fit(disp=0)
        assert slope[j] == pytest.approx(fit.params[1], rel=1e-6)
        assert p[j] == pytest.approx(fit.pvalues[1], rel=1e-6)


def test_bh_matches_statsmodels():
    p = np.random.default_rng(1).random(500) ** 3
    assert (bh_reject(p, 0.05) == multipletests(p, 0.05, "fdr_bh")[0]).all()


def test_permute_within_keeps_site_counts():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 100)
    g = rng.integers(0, 4, 100)
    z = permute_within(y, g, rng)
    for s in range(4):
        assert y[g == s].sum() == z[g == s].sum()


def _toy(n_patients=10, tiles=50, M=4, K=8, d=3, seed=0):
    rng = np.random.default_rng(seed)
    tile_patient = np.repeat(np.arange(n_patients), tiles).astype(np.int32)
    codes = rng.integers(0, K, (len(tile_patient), M)).astype(np.uint8)
    centroids = rng.normal(size=(M, K, d))
    y = np.array([1, 0] * (n_patients // 2), dtype=float)
    return codes, tile_patient, y, centroids


def test_remap_uses_training_patients_only():
    """No tile of a patient outside the training folds enters a tally.
    Changing the codes and the labels of every other patient must not change the table."""
    codes, tp, y, cen = _toy()
    train = np.zeros(10, dtype=bool)
    train[:6] = True
    table, _ = remap_table(codes, tp, y, train, cen)
    codes2, y2 = codes.copy(), y.copy()
    other = ~train[tp]
    codes2[other] = np.random.default_rng(9).integers(0, 8, (other.sum(), 4))
    y2[~train] = 1 - y2[~train]
    y2[8] = np.nan
    table2, _ = remap_table(codes2, tp, y2, train, cen)
    assert (table == table2).all()


def test_remap_empty_codeword_takes_nearest_class():
    codes, tp, y, cen = _toy()
    codes[:, 0] = np.where(codes[:, 0] == 7, 6, codes[:, 0])  # codeword 7 of part 0 unused
    cen[0, 7] = cen[0, 3] + 1e-6
    table, info = remap_table(codes, tp, y, np.ones(10, bool), cen)
    assert info["empty_codewords"][0] == 1 and table[0, 7] == table[0, 3]


def test_words_and_disagreeing():
    table = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.uint8)
    codes = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=np.uint8)
    w = tile_words(codes, table)
    assert w.tolist() == [0, 7, 1, 3]
    assert disagreeing(w, M=3).tolist() == [0, 0, 1, 1]


def test_keep_mask_falls_back_to_all_tiles():
    dis = np.array([0, 2, 2, 3, 3])
    tp = np.array([0, 0, 1, 1, 1])
    k = keep_mask(dis, 0, tp, 2)
    assert k.tolist() == [True, False, True, True, True]


def test_shares_sum_to_one():
    codes, tp, y, cen = _toy()
    w = tile_words(codes, (np.arange(8)[None, :] % 2).repeat(4, 0).astype(np.uint8))
    keep = np.random.default_rng(3).random(len(w)) < 0.7
    S = share_table(w, keep, tp, 10)
    assert np.allclose(np.asarray(S.sum(1)).ravel(), 1.0)


def test_site_scan_matches_statsmodels_lrt():
    from scipy.stats import chi2
    from slidewas.stats import logistic_scan_site
    rng = np.random.default_rng(5)
    n = 500
    site = rng.integers(0, 6, n)
    site[:30] = 6                      # site 6: ER-positive only, must be left out
    base = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 0.0])[site]
    X = np.abs(rng.normal(0, 1e-3, (n, 4))) * (rng.random((n, 4)) < 0.4)
    X[:, 0] += 1e-3 * (site == 2)       # a site-confounded word
    y = (rng.random(n) < 1 / (1 + np.exp(-(base + 800 * X[:, 1])))).astype(int)
    y[:30] = 1
    res = logistic_scan_site(X, y, site)
    keep = site != 6
    assert res["n_used"] == keep.sum() and res["converged"].all()
    D = np.eye(6)[site[keep]]
    null = sm.Logit(y[keep], D).fit(disp=0)
    for j in range(4):
        full = sm.Logit(y[keep], np.column_stack([D, X[keep, j]])).fit(disp=0)
        assert res["slope"][j] == pytest.approx(full.params[-1], rel=1e-5)
        assert res["p"][j] == pytest.approx(chi2.sf(2 * (full.llf - null.llf), 1), rel=1e-5)
        assert res["p_wald"][j] == pytest.approx(full.pvalues[-1], rel=1e-5)


def test_remap_patient_weighting_ignores_tile_counts():
    """A patient with many tiles weighs the same as one with few."""
    cen = np.zeros((1, 2, 1))
    cen[0, 1] = 1
    # patient 0 (ER+): 1000 tiles of codeword 0; patients 1, 2 (ER+): 10 tiles of codeword 1;
    # patient 3 (ER-): 10 tiles, half of each
    tp = np.concatenate([np.zeros(1000), np.ones(10), np.full(10, 2), np.full(10, 3)]).astype(np.int32)
    codes = np.concatenate([np.zeros(1000), np.ones(20), np.array([0, 1] * 5)]).astype(np.uint8)[:, None]
    y = np.array([1, 1, 1, 0], float)
    tile, _ = remap_table(codes, tp, y, np.ones(4, bool), cen, weighting="tile")
    pat, _ = remap_table(codes, tp, y, np.ones(4, bool), cen, weighting="patient")
    assert tile[0].tolist() == [1, 0]   # tile tallies: patient 0 dominates codeword 0
    assert pat[0].tolist() == [0, 1]    # per patient: ER+ share of codeword 0 is 1/3 < 1/2


def test_bh_q_matches_statsmodels_and_reject():
    from slidewas.stats import bh_q
    p = np.random.default_rng(4).random(300) ** 4
    q = bh_q(p)
    assert np.allclose(q, multipletests(p, method="fdr_bh")[1])
    assert ((q <= 0.05) == bh_reject(p, 0.05)).all()


def test_tile_strings_round_trip_and_shares():
    import base64
    from slidewas.words import string_shares, tile_strings, to_base64
    codes = np.array([[1, 2], [3, 4], [1, 2], [1, 3], [3, 4], [1, 2]], dtype=np.uint8)
    tp = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    ids, u = tile_strings(codes)
    assert (u[ids] == codes).all() and len(u) == 3
    assert base64.b64decode(to_base64(u[ids[:1]])[0]) == bytes([1, 2])
    H, kept = string_shares(ids, tp, 3, min_carriers=2)
    assert [tuple(u[k]) for k in kept] == [(1, 2), (3, 4)]          # (1, 3) is in one patient only
    assert np.allclose(H, [[0.5, 0.5], [0.5, 0.0], [0.5, 0.5]])     # shares over all of a patient's tiles


def test_capq_parts_find_correlated_blocks_and_cover_columns():
    from slidewas.quantize import capq_parts, correlation, corr_within_between
    rng = np.random.default_rng(0)
    n = 4000
    a, b = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    x = np.hstack([a + 0.3 * rng.normal(size=(n, 6)), b + 0.3 * rng.normal(size=(n, 2))]).astype(np.float32)
    x = x[:, [0, 6, 1, 2, 7, 3, 4, 5]]                           # blocks interleaved: {0,2,3,5,6,7} and {1,4}
    corr = correlation(x, chunk=700)
    assert np.allclose(corr, np.corrcoef(x.T.astype(np.float64)), atol=1e-6)
    tree = capq_parts(corr, 2, "tree")
    assert [sorted(p.tolist()) for p in tree] == [[0, 2, 3, 5, 6, 7], [1, 4]]
    leaf = capq_parts(corr, 2, "leaf")
    assert sorted(np.concatenate(leaf).tolist()) == list(range(8)) and [len(p) for p in leaf] == [4, 4]
    w, btw = corr_within_between(corr, tree)
    assert w > 0.8 > 0.1 > btw


def test_recon_sse_and_string_r2():
    from slidewas.quantize import recon_sse, string_r2, total_ss
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 4)).astype(np.float32)
    parts = [np.array([0, 3]), np.array([1, 2])]
    codes = rng.integers(0, 3, size=(50, 2)).astype(np.uint8)
    cents = [rng.normal(size=(3, 2)).astype(np.float32) for _ in parts]
    rec = np.empty_like(x)
    for j, p in enumerate(parts):
        rec[:, p] = cents[j][codes[:, j]]
    assert np.isclose(recon_sse(x, parts, codes, cents, chunk=7), ((x - rec) ** 2).sum(), rtol=1e-5)
    rows = np.array([3, 9, 20, 41])
    assert np.isclose(recon_sse(x, parts, codes, cents, rows=rows, chunk=3), ((x - rec)[rows] ** 2).sum(), rtol=1e-5)
    assert np.isclose(total_ss(x, rows=rows, chunk=3), ((x[rows] - x[rows].mean(0)) ** 2).sum(), rtol=1e-5)
    ids = codes[:, 0].astype(np.int64) * 3 + codes[:, 1]
    ids = np.unique(ids, return_inverse=True)[1]
    within = sum(((x[ids == s] - x[ids == s].mean(0)) ** 2).sum() for s in np.unique(ids))
    assert np.isclose(string_r2(x, ids, chunk=7), 1 - within / ((x - x.mean(0)) ** 2).sum(), rtol=1e-5)


def test_owner_rows_centre_inside():
    from slidewas.referee import owner_rows
    conch = np.array([[0, 0], [1024, 0], [0, 1024]])
    ref = np.array([[0, 0], [512, 512], [1024, 512], [2048, 0], [448, 448], [896, 0], [1024, 1024]])
    # 448 px tile at (448, 448): centre (672, 672) -> tile 0; at (896, 0): centre (1120, 224) -> tile 1
    assert owner_rows(conch, 1024, ref[:4], 512).tolist() == [0, 0, 1, -1]
    assert owner_rows(conch, 1024, ref[4:6], 448).tolist() == [0, 1]
    assert owner_rows(conch, 1024, ref[6:], 512).tolist() == [-1]


def _x8_toy(seed=0):
    rng = np.random.default_rng(seed)
    n_pat, per, ns, d, nf = 60, 30, 7, 5, 5
    tile_patient = np.repeat(np.arange(n_pat), per).astype(np.int32)
    patient_fold = rng.integers(0, nf, n_pat).astype(float)
    labelled = rng.random(n_pat) < 0.9
    ids = rng.integers(0, ns, n_pat * per)
    E = rng.normal(size=(ns, d))[ids] + rng.normal(size=(n_pat * per, d))
    has = rng.random(n_pat * per) < 0.95
    return tile_patient, patient_fold, labelled, ids, E, has, ns, nf


def test_coverage_and_purity_match_brute_force():
    from slidewas.referee import carriers_by_fold, covered, fold_sums, purity_scores, tile_fold
    tp, pf, lab, ids, E, has, ns, nf = _x8_toy()
    tf = tile_fold(tp, pf, lab)
    car = carriers_by_fold(ids, tp, pf, lab, nf)
    cov = covered(ids, tf, car, 4, nf)
    sums, cnt = fold_sums(E, ids, tf, has, ns, nf, chunk=97)
    score = purity_scores(E, ids, tf, cov, has, sums, cnt, nf, chunk=53)
    for t in range(0, len(ids), 7):
        k = tf[t]
        if k < 0:
            assert not cov[t] and np.isnan(score[t])
            continue
        tr_pat = lab & (pf != k) & (pf != (k + 1) % nf)
        carriers = len(np.unique(tp[(ids == ids[t]) & tr_pat[tp]]))
        assert cov[t] == (carriers >= 4)
        if not (cov[t] and has[t]):
            assert np.isnan(score[t])
            continue
        tr = tr_pat[tp] & has
        mu = E[tr].mean(0)
        c = E[tr & (ids == ids[t])].mean(0) - mu
        e = E[t] - mu
        assert score[t] == pytest.approx(e @ c / np.linalg.norm(e) / np.linalg.norm(c), rel=1e-5)


def test_pick_takes_the_coarsest_tied_candidate():
    from slidewas.referee import pick
    rng = np.random.default_rng(3)
    purity = np.array([0.10, 0.30, 0.31, 0.50])
    boot = purity + rng.normal(0, 0.004, (2000, 4))
    eff = np.array([10, 100, 1000, 5000])
    cand = np.array([True, True, True, False])
    p, P, tied = pick(purity, boot, eff, cand, seed_noise=0.0)
    assert P == 2 and p == 1 and tied == [1, 2]
    assert pick(purity, boot, eff, cand, seed_noise=0.0001)[0] == 1
