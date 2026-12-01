"""X12: residuals, exact permutation moments and saddlepoint tails of `slidewas.spa`."""
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp, ndtr

from slidewas import spa
from slidewas.permtest import general_moments, null_moments, site_ranks


def _shares(rng, n, k, carriers=0.15):
    """Zero-inflated, right-skewed columns like string shares (every column has carriers)."""
    X = rng.gamma(0.6, 0.02, size=(n, k)) * (rng.random((n, k)) < carriers)
    X[:3] += 0.001
    return X


def _perm_draws(r, sidx, B, rng):
    """B permutations of r within site (rows of the result)."""
    order = np.argsort(sidx, kind="stable")
    P = np.argsort(sidx[order] + rng.random((B, len(r))), axis=1)
    out = np.empty((B, len(r)))
    out[:, order] = r[order][P]
    return out


def test_moments_by_enumeration():
    rng = np.random.default_rng(0)
    sidx = np.array([0, 0, 0, 1, 1, 1, 1])
    r = spa.residual_continuous(rng.normal(size=7), sidx)
    X = rng.random((7, 3))
    T, sd = spa.perm_z(X, r, sidx)
    vals = []
    for p0 in itertools.permutations(range(3)):
        for p1 in itertools.permutations(range(3, 7)):
            rp = r.copy()
            rp[:3], rp[3:] = r[list(p0)], r[list(p1)]
            vals.append(rp @ X)
    vals = np.array(vals)
    assert np.allclose(vals.mean(0), 0, atol=1e-12)
    assert np.allclose(vals.std(0), sd, rtol=1e-10)
    assert np.allclose(T, r @ X)


def test_binary_z_is_x9_z():
    rng = np.random.default_rng(1)
    sidx = rng.integers(0, 5, 300)
    y = (rng.random(300) < 0.3).astype(float)
    X = _shares(rng, 300, 50)
    T, sd = spa.perm_z(X, spa.residual_binary(y, sidx), sidx)
    E, sd9 = null_moments(X, y, sidx)
    assert np.allclose(T / sd, (y @ X - E) / sd9, rtol=1e-10)
    E2, sd2 = general_moments(X, y, sidx)
    assert np.allclose(E2, E) and np.allclose(sd2, sd9)


def test_survival_residual_is_logrank_score():
    rng = np.random.default_rng(2)
    n = 120
    sidx = rng.integers(0, 3, n)
    time = rng.integers(1, 30, n).astype(float)    # ties on purpose
    event = (rng.random(n) < 0.4).astype(float)
    x = rng.random(n)
    r = spa.residual_survival(time, event, sidx)
    for s in range(3):
        assert abs(r[sidx == s].sum()) < 1e-10
    U = 0.0                                        # stratified log-rank score, Breslow ties
    for s in range(3):
        m = sidx == s
        for u in np.unique(time[m & (event > 0)]):
            risk = m & (time >= u)
            d = m & (time == u) & (event > 0)
            U += x[d].sum() - d.sum() * x[risk].mean()
    assert r @ x == pytest.approx(U, rel=1e-10)


def _tiny_binary():
    """Two sites (7 and 6 patients; 3 and 4 positives), carriers and ties."""
    sidx = np.array([0] * 7 + [1] * 6)
    y = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], dtype=float)
    X = np.array([[0.0, 0.3, 0.1], [0.2, 0.0, 0.1], [0.0, 0.0, 0.1], [0.5, 0.1, 0.0], [0.0, 0.0, 0.3],
                  [0.1, 0.0, 0.1], [0.0, 0.2, 0.0], [0.0, 0.4, 0.2], [0.3, 0.0, 0.2], [0.0, 0.0, 0.2],
                  [0.0, 0.1, 0.0], [0.2, 0.0, 0.2], [0.0, 0.6, 0.2]])
    return sidx, y, X


def _enumerate_T(X, y, sidx):
    """Every value of T = y @ X under permutation within site, with its probability."""
    out = {}
    subsets = []
    for s in np.unique(sidx):
        rows = np.flatnonzero(sidx == s)
        subsets.append([np.array(c) for c in itertools.combinations(rows, int(y[rows].sum()))])
    w = 1.0 / np.prod([len(c) for c in subsets])
    vals = []
    for combo in itertools.product(*subsets):
        idx = np.concatenate(combo)
        vals.append(X[idx].sum(0))
    return np.array(vals), w


def test_hyper_cgf_is_exact():
    sidx, y, X = _tiny_binary()
    vals, w = _enumerate_T(X, y, sidx)
    base = X == 0
    sites = spa._hyper_sites(X, y, spa.site_codes(sidx), base, 2)
    for t in (np.array([0.0, 0.0, 0.0]), np.array([3.0, -7.0, 40.0]), np.array([-60.0, 25.0, -5.0])):
        K, K1, K2 = spa._hyper_cgf(t, sites)
        A = vals * t
        Kx = logsumexp(A, axis=0) + np.log(w)
        P = np.exp(A - logsumexp(A, axis=0))
        mu = (P * vals).sum(0)
        assert np.allclose(K, Kx, rtol=1e-10, atol=1e-10)
        assert np.allclose(K1, mu, rtol=1e-10)
        assert np.allclose(K2, (P * vals ** 2).sum(0) - mu ** 2, rtol=1e-8, atol=1e-14)


def test_binary_edges_exact():
    sidx, y, X = _tiny_binary()
    vals, w = _enumerate_T(X, y, sidx)
    lo_y = np.zeros_like(y)                        # put the positives on the smallest values: T at its minimum
    for s in (0, 1):
        rows = np.flatnonzero(sidx == s)
        k = int(y[rows].sum())
        lo_y[rows[np.argsort(X[rows, 0], kind="stable")[:k]]] = 1
    T = lo_y @ X
    up, dn = spa.binary_edges(X, lo_y, sidx, T)
    assert dn[0] == pytest.approx(w * (vals[:, 0] <= T[0] + 1e-12).sum(), rel=1e-12)


def test_iid_base_rows_match_dense():
    rng = np.random.default_rng(3)
    sidx = rng.integers(0, 4, 90)
    r = spa.residual_continuous(rng.normal(size=90), sidx)
    X = _shares(rng, 90, 6, 0.3)
    Xc = spa.centre(X, sidx)
    base = X == 0
    S = 4
    bval, bcnt = spa._base_values(Xc, base, sidx, S)
    sites = []
    for s in range(S):
        rows = np.flatnonzero(sidx == s)
        v, cnt = np.unique(r[rows], return_counts=True)
        ri, ci = np.nonzero(~base[rows])
        sites.append((rows[ri], ci, v, np.log(cnt / cnt.sum())))
    t = np.array([0.5, -3.0, 20.0, -40.0, 1.0, 9.0])
    K, K1, K2 = spa._iid_cgf(Xc, t, sites, bval, bcnt)
    Kd = np.zeros(6)
    for i in range(90):
        v = r[sidx == sidx[i]]
        Kd += logsumexp(np.outer(t * Xc[i], v), axis=1) - np.log(len(v))
    assert np.allclose(K, Kd, rtol=1e-10, atol=1e-12)
    h = 1e-5
    Kp, K1p, _ = spa._iid_cgf(Xc, t + h, sites, bval, bcnt)
    Km, K1m, _ = spa._iid_cgf(Xc, t - h, sites, bval, bcnt)
    assert np.allclose((Kp - Km) / (2 * h), K1, rtol=1e-5, atol=1e-10)
    assert np.allclose((K1p - K1m) / (2 * h), K2, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize("kind,stat", [("binary", "share"), ("binary", "rank"), ("continuous", "share"),
                                       ("survival", "share"), ("survival", "rank")])
def test_tails_match_permutation(kind, stat):
    """Saddlepoint against 400,000 permutations within site, for columns whose exact one-sided p is 1e-4 to 0.01
    (at least 40 draws beyond). Median relative error below 15 %. Anti-conservative errors (p too small) below
    1.6 x on the exact-CGF path (binary) and 2 x on the independent-draw path (continuous, survival); conservative
    errors below 2.5 x and 3 x."""
    rng = np.random.default_rng(4)
    n, k = 240, 600
    sidx = np.sort(rng.integers(0, 6, n))
    X = _shares(rng, n, k)
    y = None
    if kind == "binary":
        y = (rng.random(n) < 0.12).astype(float)                 # unbalanced: skewed null
        r = spa.residual_binary(y, sidx)
    elif kind == "continuous":
        r = spa.residual_continuous(rng.exponential(size=n), sidx)
    else:
        r = spa.residual_survival(rng.exponential(size=n), (rng.random(n) < 0.3).astype(float), sidx)
    beta = np.where(np.arange(k) % 2 == 0, 0.0, np.linspace(0.05, 0.8, k))
    X = X * np.exp(np.outer(r / r.std(), beta * np.sign(rng.normal(size=k))))
    base = X == 0
    if stat == "rank":
        X = site_ranks(X, sidx)
    res = spa.scan(X, kind, sidx, base, y=y, r=r, cutoff=0.0)
    T = r @ X
    B = 400_000
    ge, le = np.zeros(k), np.zeros(k)
    for _ in range(B // 20_000):
        Tb = _perm_draws(r, sidx, 20_000, rng) @ X
        ge += (Tb >= T - 1e-12).sum(0)
        le += (Tb <= T + 1e-12).sum(0)
    p_up, p_dn = ge / B, le / B
    p_one = np.minimum(p_up, p_dn)
    est = np.where(p_up <= p_dn, res["p_upper"], res["p_lower"])
    sel = (p_one >= 1e-4) & (p_one <= 1e-2)
    assert sel.sum() >= 5
    err = np.log(est[sel] / p_one[sel])
    anti, cons = (1.6, 2.5) if kind == "binary" else (2.0, 3.0)
    assert np.median(np.abs(err)) < np.log(1.15)
    assert err.min() > -np.log(anti) and err.max() < np.log(cons)
    assert res["spa_ok"].all()


def test_edge_gives_exact_tail_and_other_tail_one():
    """No positive carries the string: T is at its least value. The lower tail is the exact atom, the upper tail
    is 1, and the two-sided p is twice the atom (never 0)."""
    rng = np.random.default_rng(7)
    n = 300
    sidx = np.repeat(np.arange(5), 60)
    y = (rng.random(n) < 0.2).astype(float)
    X = _shares(rng, n, 40, 0.1)
    X[y > 0, :5] = 0.0                              # five strings no positive carries
    X[np.flatnonzero(y == 0)[:25], :5] += 0.01      # keep carriers among the controls
    res = spa.scan(X, "binary", sidx, X == 0, y=y)
    up, dn = spa.binary_edges(X, y, sidx, y @ X)
    assert np.all(np.isfinite(dn[:5]))
    assert np.allclose(res["p_lower"][:5], np.minimum(dn[:5], 1 / (1 + res["z"][:5] ** 2)))
    assert np.all(res["p_upper"][:5] == 1.0)
    assert np.allclose(res["p_two"][:5], np.minimum(1, 2 * res["p_lower"][:5]))
    assert np.all(res["p_two"] > 0)


def test_normal_tail_inside_cutoff():
    rng = np.random.default_rng(6)
    sidx = rng.integers(0, 3, 100)
    y = (rng.random(100) < 0.5).astype(float)
    X = _shares(rng, 100, 30, 0.6)
    res = spa.scan(X, "binary", sidx, X == 0, y=y, cutoff=np.inf)
    cap = 1 / (1 + res["z"] ** 2)
    assert np.allclose(res["p_two"], np.minimum(1, 2 * np.minimum(ndtr(-np.abs(res["z"])), cap)))


def test_single_class_site_is_a_constant():
    """A site whose patients are all positives (or all negatives) adds a fixed amount to T under permutation within
    site, so adding one leaves every tail unchanged. (X30: a global permutation can leave a small site with one
    class; T counted its sum while the CGF and the edges left the site out, and the tails broke down.)"""
    rng = np.random.default_rng(11)
    n = 240
    sidx = np.repeat(np.arange(4), 60)
    y = (rng.random(n) < 0.4).astype(float)
    X = rng.dirichlet(np.ones(30), size=n)          # dense shares, like a few dozen clusters
    ref = spa.scan(X, "binary", sidx, X == 0, y=y)
    for fill in (1.0, 0.0):
        Xa = np.vstack([X, rng.dirichlet(np.ones(30), size=4)])
        ya = np.concatenate([y, np.full(4, fill)])
        sa = np.concatenate([sidx, np.full(4, 4)])
        res = spa.scan(Xa, "binary", sa, Xa == 0, y=ya)
        np.testing.assert_allclose(res["z"], ref["z"], rtol=1e-10)
        np.testing.assert_allclose(res["p_two"], ref["p_two"], rtol=1e-8)
        assert res["spa_ok"].tolist() == ref["spa_ok"].tolist()
