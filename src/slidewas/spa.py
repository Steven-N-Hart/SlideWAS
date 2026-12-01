"""X12: a cheap null for the share test of X9, for binary, continuous and survival labels.

For one label, the patients tested and their sites, `r` is the label's null residual given site. It sums to 0 within
each site:
  binary      y - the share of positives in the site;
  continuous  the rank-based inverse normal transform of y (Blom, over the patients tested), minus its site mean;
  survival    the martingale residual of the null Cox model stratified by site: event - the site's Nelson-Aalen
              cumulative hazard at the patient's time (ties by Breslow). T below is then the stratified log-rank score.

For a column x of X (a string's shares, or their ranks within site), T = sum_i x_i r_i. Permuting the label within site
permutes r within site, so E T = 0 and, exactly,
  Var T = sum_s (sum_{i in s} r_i^2) (sum_{i in s} (x_i - xbar_s)^2) / (n_s - 1).
For a binary label z = T / sd T is the z of X9 (`permtest.null_moments`).

The tails (one-sided; the two-sided p is twice the smaller, X9's rule):
  binary      the Lugannani-Rice saddlepoint approximation from the exact cumulant generating function of the
              permutation: sites are independent, and in a site the sum of x over k positives drawn without
              replacement has E exp(t sum) = e_k(exp(t x)) / C(n, k), an elementary symmetric polynomial
              (`hyper_tails`). Exact at the two edges of the support (`binary_edges`).
  continuous, survival
              the Lugannani-Rice approximation for T* = sum_i xc_i R_i, with xc = x centred within site and each R_i
              drawn on its own from the residuals of i's site, read at q = z sqrt(K''(0)) so that the first two
              moments are those of the permutation (`iid_tails`).
Within |z| < `cutoff` the normal tail is used. Every tail is capped by Cantelli's bound 1 / (1 + z^2), which holds for
any distribution with the exact mean and variance.

Speed: within a site, all patients who do not carry a string have the same value of x (share 0, or the tied rank of
the zeros). `base` marks them, so they enter each site's CGF once (in closed form) and only carriers are visited.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp, ndtr
from scipy.stats import norm, rankdata

KINDS = ("binary", "continuous", "survival")


# ---------------------------------------------------------------- residuals and the exact moments

def site_codes(site) -> np.ndarray:
    """0..S-1 for each patient's site."""
    return np.unique(np.asarray(site), return_inverse=True)[1]


def blom(y: np.ndarray) -> np.ndarray:
    """Rank-based inverse normal transform (Blom), ties averaged."""
    return norm.ppf((rankdata(y) - 0.375) / (len(y) + 0.25))


def _site_mean(v: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    S = int(sidx.max()) + 1
    return (np.bincount(sidx, weights=v, minlength=S) / np.bincount(sidx, minlength=S))[sidx]


def residual_binary(y: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return y - _site_mean(y, site_codes(sidx))


def residual_continuous(y: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    g = blom(np.asarray(y, dtype=np.float64))
    return g - _site_mean(g, site_codes(sidx))


def residual_survival(time: np.ndarray, event: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """event - Lambda_s(time): the Nelson-Aalen hazard of the patient's site at its time, d / n at each event time
    (the at-risk set holds the patients whose time is at least that time)."""
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.float64)
    r = np.zeros(len(time))
    for s in np.unique(sidx):
        m = np.flatnonzero(sidx == s)
        t, d = time[m], event[m]
        ut = np.unique(t[d > 0])
        if len(ut) == 0:
            continue
        deaths = np.array([d[t == u].sum() for u in ut])
        at_risk = np.array([(t >= u).sum() for u in ut])
        H = np.cumsum(deaths / at_risk)
        k = np.searchsorted(ut, t, side="right")          # event times <= t
        r[m] = d - np.where(k > 0, H[np.maximum(k - 1, 0)], 0.0)
    return r


def residuals(kind: str, sidx: np.ndarray, y=None, time=None, event=None) -> np.ndarray:
    if kind == "binary":
        return residual_binary(y, sidx)
    if kind == "continuous":
        return residual_continuous(y, sidx)
    if kind == "survival":
        return residual_survival(time, event, sidx)
    raise ValueError(f"unknown label kind {kind!r}")


def _indicator(sidx: np.ndarray) -> np.ndarray:
    G = np.zeros((int(sidx.max()) + 1, len(sidx)))
    G[sidx, np.arange(len(sidx))] = 1.0
    return G


def centre(X: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """X minus the mean of each column within site."""
    sidx = site_codes(sidx)
    G = _indicator(sidx)
    return X - ((G @ X) / G.sum(1)[:, None])[sidx]


def perm_z(X: np.ndarray, r: np.ndarray, sidx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """T = r @ X and its exact sd under permutation of r within site. Sites of one patient carry no weight."""
    X = np.asarray(X, dtype=np.float64)
    G = _indicator(site_codes(sidx))
    n_s = G.sum(1)
    a = np.where(n_s > 1, (G @ (r ** 2)) / np.maximum(n_s - 1, 1), 0.0)
    Sx, Sx2 = G @ X, G @ (X ** 2)
    var = a @ np.maximum(Sx2 - Sx ** 2 / n_s[:, None], 0.0)
    return r @ X, np.sqrt(var)


def cantelli(z: np.ndarray) -> np.ndarray:
    """Cantelli's bound on one tail at |z| standard deviations from the mean, for any distribution."""
    return 1.0 / (1.0 + np.nan_to_num(z) ** 2)


def _cap(upper, lower, z):
    """Cantelli's bound on the tail in the observed direction."""
    cb = cantelli(z)
    zz = np.nan_to_num(z)
    return np.where(zz > 0, np.minimum(upper, cb), upper), np.where(zz < 0, np.minimum(lower, cb), lower)


def _base_values(X: np.ndarray, base: np.ndarray, sidx: np.ndarray, S: int, rtol: float = 1e-9):
    """The value of x shared by the `base` rows of each site, for each column (S x c), and their counts (S x c).
    Raises if the base rows of a site do not share one value."""
    c = X.shape[1]
    val = np.zeros((S, c))
    cnt = np.zeros((S, c), dtype=np.int64)
    for s in range(S):
        m = sidx == s
        B = base[m]
        cnt[s] = B.sum(0)
        hi = np.where(B, X[m], -np.inf).max(0)
        lo = np.where(B, X[m], np.inf).min(0)
        has = cnt[s] > 0
        if np.any(has & (hi - lo > rtol * (1 + np.abs(hi)))):
            raise ValueError("The base rows of a site do not share one value of x.")
        val[s] = np.where(has, hi, 0.0)
    return val, cnt


def _lr(t, q, K, K2):
    """Lugannani-Rice one-sided tails at the saddlepoint t of q."""
    w = np.sign(t) * np.sqrt(np.maximum(2 * (t * q - K), 0.0))
    u = t * np.sqrt(np.maximum(K2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = norm.pdf(w) * (1 / u - 1 / w)
        up = np.where(t > 0, ndtr(-w) + corr, 1 - (ndtr(w) - corr))
        dn = np.where(t < 0, ndtr(w) - corr, 1 - (ndtr(-w) + corr))
    good = np.isfinite(up) & np.isfinite(dn) & (np.abs(w) > 0)
    return up, dn, good


def _newton(cgf, q, t0, scale, max_iter=60, tol=1e-9):
    """Solve K'(t) = q for each column (K convex), Newton steps kept inside a bracket."""
    t = t0.copy()
    lo = np.full(len(t), -np.inf)
    hi = np.full(len(t), np.inf)
    done = np.zeros(len(t), dtype=bool)
    for _ in range(max_iter):
        K, K1, K2 = cgf(t)
        f = K1 - q
        done = np.abs(f) <= tol * scale
        if done.all():
            break
        hi = np.where(f > 0, np.minimum(hi, t), hi)
        lo = np.where(f < 0, np.maximum(lo, t), lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = t - f / np.where(K2 > 0, K2, np.nan)
        inside = np.isfinite(step) & (step > lo) & (step < hi)
        both = np.isfinite(lo) & np.isfinite(hi)
        above = np.where(lo > 0, 2 * lo, 0.5 * lo)               # a root lies above lo and below hi
        below = np.where(hi < 0, 2 * hi, 0.5 * hi)
        t = np.where(done, t, np.where(inside, step, np.where(both, 0.5 * (lo + hi),
                                                                 np.where(np.isfinite(lo), above, below))))
    K, K1, K2 = cgf(t)
    return t, K, K2, done


def _start(z):
    upper = np.where(np.isfinite(z), ndtr(-np.nan_to_num(z)), 1.0)
    lower = np.where(np.isfinite(z), ndtr(np.nan_to_num(z)), 1.0)
    return upper, lower, np.ones(len(z), dtype=bool)


# ---------------------------------------------------------------- continuous and survival labels

def _iid_cgf(Xc, t, sites, bval, bcnt):
    """K, K', K'' of T* = sum_i xc_i R_i at t (one per column). `sites`: carrier rows and columns of the site, its
    distinct residuals and log weights; base rows enter once per site and column, weighted by their count."""
    c = Xc.shape[1]
    K, K1, K2 = np.zeros(c), np.zeros(c), np.zeros(c)
    allc = np.arange(c)
    for s, (ri, ci, v, lw) in enumerate(sites):
        if len(v) == 1:
            continue
        for x, cols, wgt in ((Xc[ri, ci], ci, 1.0), (bval[s], allc, bcnt[s])):
            if len(x) == 0:
                continue
            A = (x * t[cols])[:, None] * v + lw
            L = logsumexp(A, axis=1)
            P = np.exp(A - L[:, None])
            m1 = P @ v
            m2 = np.maximum(P @ (v * v) - m1 ** 2, 0.0)
            K += np.bincount(cols, weights=wgt * L, minlength=c)
            K1 += np.bincount(cols, weights=wgt * x * m1, minlength=c)
            K2 += np.bincount(cols, weights=wgt * x * x * m2, minlength=c)
    return K, K1, K2


def iid_tails(X: np.ndarray, r: np.ndarray, sidx: np.ndarray, z: np.ndarray, base: np.ndarray, cutoff: float = 0.5,
              chunk: int = 2048):
    """One-sided tails of T = r @ X for a residual permuted within site (continuous or survival label): the
    saddlepoint approximation of the independent-draw model, moment-matched (module text). Returns the upper and
    lower tails and whether the saddlepoint was found."""
    X = np.asarray(X, dtype=np.float64)
    sidx = site_codes(sidx)
    S = int(sidx.max()) + 1
    upper, lower, ok = _start(z)
    todo = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= cutoff))
    atoms = []
    for s in range(S):
        v, cnt = np.unique(r[sidx == s], return_counts=True)
        atoms.append((v, np.log(cnt / cnt.sum())))
    m2_site = np.array([np.exp(lw) @ (v * v) for v, lw in atoms])
    for start in range(0, len(todo), chunk):
        cols = todo[start:start + chunk]
        Xc = centre(X[:, cols], sidx)
        B = base[:, cols]
        bval, bcnt = _base_values(Xc, B, sidx, S)
        sites = []
        for s in range(S):
            rows = np.flatnonzero(sidx == s)
            ri, ci = np.nonzero(~B[rows])
            sites.append((rows[ri], ci, *atoms[s]))
        K2_0 = (Xc ** 2 * m2_site[sidx][:, None]).sum(0)
        q = z[cols] * np.sqrt(K2_0)
        t, K, K2, done = _newton(lambda tt: _iid_cgf(Xc, tt, sites, bval, bcnt), q, q / K2_0, np.sqrt(K2_0))
        up, dn, good = _lr(t, q, K, K2)
        good &= done
        upper[cols] = np.where(good, np.clip(up, 0, 1), upper[cols])
        lower[cols] = np.where(good, np.clip(dn, 0, 1), lower[cols])
        ok[cols] = good
    return (*_cap(upper, lower, z), ok)


# ---------------------------------------------------------------- binary labels

def _hyper_cgf(t, sites):
    """K, K', K'' of T = sum of x over the positives (k_s drawn without replacement in each site) at t, one per
    column. In a site, E exp(t sum_{i in S} x_i) over k-subsets S is e_k(exp(t x)) / C(n, k). With its first two
    tilted moments it is built by dynamic programming: the m base patients of one value b first, in closed form
    (C(m, j) w^j for j of them), then the carriers one at a time. The smaller group is drawn (T_s = sum x - the
    negatives' sum)."""
    c = len(t)
    K, K1, K2 = np.zeros(c), np.zeros(c), np.zeros(c)
    for slots, kk, sign, lc, total, lo_mean, hi_mean, b, nb in sites:
        tau = sign * t
        m = np.where(tau >= 0, hi_mean, lo_mean)                 # the heaviest subset then has weight about 1
        jj = np.arange(kk + 1)[:, None]
        with np.errstate(invalid="ignore"):
            lC = gammaln(nb + 1) - gammaln(jj + 1) - gammaln(np.maximum(nb - jj, 0) + 1)
        lE = np.where(jj <= nb, lC + jj * tau * (b - m), -np.inf)
        top = lE.max(0)
        E0 = np.exp(lE - top)
        logscale = top.copy()
        E1 = jj * b * E0
        E2 = (jj * b) ** 2 * E0
        for i, (xi, live) in enumerate(slots):
            e = np.where(live, np.exp(np.where(live, tau * (xi - m), 0.0)), 0.0)
            a0, a1, a2 = E0[:-1], E1[:-1], E2[:-1]
            n0 = E0[1:] + e * a0
            n1 = E1[1:] + e * (a1 + xi * a0)
            n2 = E2[1:] + e * (a2 + 2 * xi * a1 + xi * xi * a0)
            E0[1:], E1[1:], E2[1:] = n0, n1, n2
            if i % 8 == 7:
                sc = E0.max(0)
                sc = np.where(sc > 0, sc, 1.0)
                E0, E1, E2 = E0 / sc, E1 / sc, E2 / sc
                logscale += np.log(sc)
        mu = E1[kk] / E0[kk]
        var = np.maximum(E2[kk] / E0[kk] - mu ** 2, 0.0)
        Ks = np.log(E0[kk]) + logscale + tau * kk * m - lc
        if sign > 0:
            K += Ks
            K1 += mu
        else:
            K += t * total + Ks
            K1 += total - mu
        K2 += var
    return K, K1, K2


def _hyper_sites(X, y, sidx, base, S):
    """For each site with both classes: the carrier slots (value and whether live, per column; padded), the size and
    side of the drawn group, log C(n, k), the column totals, the means of its k smallest and k largest values, and
    the base value and count of each column."""
    bval, bcnt = _base_values(X, base, sidx, S)
    cols = np.arange(X.shape[1])
    out = []
    for s in range(S):
        rows = np.flatnonzero(sidx == s)
        n, k = len(rows), int(y[rows].sum())
        if k == 0 or k == n:
            continue
        kk, sign = (k, 1) if k <= n - k else (n - k, -1)
        Xs, Bs = X[rows], base[rows]
        order = np.argsort(Bs, axis=0, kind="stable")             # carriers first in each column
        ncar = int((~Bs).sum(0).max())
        slots = [(Xs[order[i], cols], ~Bs[order[i], cols]) for i in range(ncar)]
        xs = np.sort(Xs, axis=0)
        out.append((slots, kk, sign, gammaln(n + 1) - gammaln(kk + 1) - gammaln(n - kk + 1), Xs.sum(0),
                    xs[:kk].mean(0), xs[n - kk:].mean(0), bval[s], bcnt[s]))
    return out


def binary_edges(X: np.ndarray, y: np.ndarray, sidx: np.ndarray, T: np.ndarray, rtol: float = 1e-9):
    """Exact tails at the edges of the permutation support of T = y @ X (binary y, permuted within site). The least T
    takes the k_s smallest x of each site; if T_obs equals it, P(T <= T_obs) = prod_s C(b_s, k_s - a_s) / C(n_s, k_s),
    with a_s values below and b_s values equal to the k_s-th smallest. Likewise for the largest T. NaN elsewhere."""
    def lcomb(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    X = np.asarray(X, dtype=np.float64)
    sidx = site_codes(sidx)
    c = X.shape[1]
    tmin, tmax, lpmin, lpmax = np.zeros(c), np.zeros(c), np.zeros(c), np.zeros(c)
    for s in range(int(sidx.max()) + 1):
        m = sidx == s
        n, ks = int(m.sum()), int(y[m].sum())
        if ks == 0 or ks == n:
            continue
        xs = np.sort(X[m], axis=0)
        v = xs[ks - 1]
        tie = rtol * (1 + np.abs(v))
        a, b = (xs < v - tie).sum(0), (np.abs(xs - v) <= tie).sum(0)
        tmin += xs[:ks].sum(0)
        lpmin += lcomb(b, ks - a) - lcomb(n, ks)
        v = xs[n - ks]
        tie = rtol * (1 + np.abs(v))
        a, b = (xs > v + tie).sum(0), (np.abs(xs - v) <= tie).sum(0)
        tmax += xs[n - ks:].sum(0)
        lpmax += lcomb(b, ks - a) - lcomb(n, ks)
    tol = rtol * (1 + np.abs(T))
    return np.where(T >= tmax - tol, np.exp(lpmax), np.nan), np.where(T <= tmin + tol, np.exp(lpmin), np.nan)


def hyper_tails(X: np.ndarray, y: np.ndarray, sidx: np.ndarray, z: np.ndarray, base: np.ndarray, cutoff: float = 0.5,
                chunk: int = 1024):
    """One-sided tails P(T >= T_obs), P(T <= T_obs) of T = y @ X for a binary label permuted within site, from the
    exact CGF; exact at the edges of the support. Also whether the saddlepoint was found."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sidx = site_codes(sidx)
    S = int(sidx.max()) + 1
    upper, lower, ok = _start(z)
    todo = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= cutoff))
    todo = todo[np.argsort((~base[:, todo]).sum(0), kind="stable")]   # similar carrier counts share a chunk
    k_site, n_site = np.bincount(sidx, y, S), np.bincount(sidx, minlength=S)
    mixed = ((k_site > 0) & (k_site < n_site))[sidx]                # a site with one class adds a constant to T,
    T = y[mixed] @ X[mixed]                                         # which the CGF and the edges leave out
    for start in range(0, len(todo), chunk):
        cols = todo[start:start + chunk]
        sites = _hyper_sites(X[:, cols], y, sidx, base[:, cols], S)
        q = T[cols]
        _, mean0, var0 = _hyper_cgf(np.zeros(len(cols)), sites)
        t, K, K2, done = _newton(lambda tt: _hyper_cgf(tt, sites), q, (q - mean0) / var0, np.sqrt(var0))
        up, dn, good = _lr(t, q, K, K2)
        good &= done
        upper[cols] = np.where(good, np.clip(up, 0, 1), upper[cols])
        lower[cols] = np.where(good, np.clip(dn, 0, 1), lower[cols])
        ok[cols] = good
    eu, el = binary_edges(X, y, sidx, T)
    upper = np.where(np.isfinite(eu), eu, np.where(np.isfinite(el), 1.0, upper))   # at an edge the other tail is 1
    lower = np.where(np.isfinite(el), el, np.where(np.isfinite(eu), 1.0, lower))
    return (*_cap(upper, lower, z), ok)


# ---------------------------------------------------------------- one scan

def two_sided(upper: np.ndarray, lower: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Twice the one-sided p in the observed direction, the sign of z (X9's rule), at most 1. (X9 took
    the smaller of its two Monte Carlo tails, which is the same; an approximation's tail opposite to the observed
    direction can break down near an edge of the support, so it is never used.)"""
    one = np.where(np.nan_to_num(z) >= 0, upper, lower)
    return np.where(np.isfinite(z), np.minimum(1.0, 2 * one), 1.0)


def scan(X: np.ndarray, kind: str, sidx: np.ndarray, base: np.ndarray, y=None, r=None, cutoff: float = 0.5) -> dict:
    """z, the saddlepoint two-sided p and one-sided tails, and the normal two-sided p, of every column of X.
    Binary: pass y (0/1); continuous and survival: pass the residual r. `base` marks, per column, the patients
    whose x is their site's shared value (the non-carriers)."""
    if kind == "binary":
        r = residual_binary(y, sidx)
    T, sd = perm_z(X, r, sidx)
    z = np.where(sd > 0, T / np.where(sd > 0, sd, 1.0), np.nan)
    if kind == "binary":
        up, dn, ok = hyper_tails(X, y, sidx, z, base, cutoff)
    else:
        up, dn, ok = iid_tails(X, r, sidx, z, base, cutoff)
    p_norm = np.where(np.isfinite(z), 2 * ndtr(-np.abs(np.nan_to_num(z))), 1.0)
    return {"z": z, "p_upper": up, "p_lower": dn, "p_two": two_sided(up, dn, z), "p_norm": p_norm, "spa_ok": ok}
