"""The scan, the score and the bootstrap."""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from sklearn.metrics import roc_auc_score


def logistic_scan(X: np.ndarray, y: np.ndarray, max_iter: int = 50, tol: float = 1e-8):
    """For each column x of X, the logistic regression y ~ 1 + x, by Newton steps
    on all columns at once. Returns slope, Wald p-value and convergence, on the scale of x.

    Each column is standardized for the fit and the slope is scaled back, so that small
    shares do not make the steps ill-conditioned.
    """
    X = np.asarray(X, dtype=np.float64)
    n, W = X.shape
    mu, sd = X.mean(0), X.std(0)
    sd_safe = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd_safe
    y = y.astype(np.float64)[:, None]
    p0 = np.clip(y.mean(), 1e-12, 1 - 1e-12)
    a = np.full(W, np.log(p0 / (1 - p0)))
    b = np.zeros(W)
    converged = np.zeros(W, dtype=bool)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(a + b * Z)))
        w = p * (1 - p)
        r = y - p
        g0, g1 = r.sum(0), (r * Z).sum(0)
        h00, h01, h11 = w.sum(0), (w * Z).sum(0), (w * Z * Z).sum(0)
        det = h00 * h11 - h01 ** 2
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        converged = (np.abs(da) < tol) & (np.abs(db) < tol)
        if converged.all():
            break
    p = 1.0 / (1.0 + np.exp(-(a + b * Z)))
    w = p * (1 - p)
    h00, h01, h11 = w.sum(0), (w * Z).sum(0), (w * Z * Z).sum(0)
    se_b = np.sqrt(h00 / (h00 * h11 - h01 ** 2))
    pval = 2 * st.norm.sf(np.abs(b / se_b))
    slope = b / sd_safe
    bad = sd == 0
    slope[bad], pval[bad], converged[bad] = 0.0, 1.0, False
    return slope, pval, converged


def informative(y: np.ndarray, site: np.ndarray) -> np.ndarray:
    """Patients of sites where both classes occur. With a site term, the patients of a
    site with one class only carry no information on the word (their site term diverges)."""
    keep = np.zeros(len(y), dtype=bool)
    for s in np.unique(site):
        m = site == s
        if 0 < y[m].sum() < m.sum():
            keep |= m
    return keep


def logistic_scan_site(X: np.ndarray, y: np.ndarray, site: np.ndarray, max_iter: int = 50,
                       tol: float = 1e-8, max_step: float = 5.0) -> dict:
    """The scan with a site term. For each column x of X: y ~ site + x against y ~ site,
    by likelihood ratio (1 df). Patients of sites with one class only are left out.

    The site intercepts are indicator columns, so each Newton step is solved with the
    Schur complement of the diagonal site block: all words at once, O(n) per word.
    Returns slope (scale of x), LRT p, Wald p, convergence and the patients used.
    """
    keep = informative(np.asarray(y, int), np.asarray(site))
    n_words = X.shape[1]
    out = {"slope": np.zeros(n_words), "p": np.ones(n_words), "p_wald": np.ones(n_words),
           "converged": np.zeros(n_words, dtype=bool), "n_used": int(keep.sum())}
    if keep.sum() == 0 or n_words == 0:
        return out
    X = np.asarray(X, dtype=np.float64)[keep]
    yv = np.asarray(y, dtype=np.float64)[keep]
    _, sidx = np.unique(np.asarray(site)[keep], return_inverse=True)
    G = np.zeros((len(yv), sidx.max() + 1))
    G[np.arange(len(yv)), sidx] = 1.0
    mu, sd = X.mean(0), X.std(0)
    ok = sd > 0
    Z = (X - mu) / np.where(ok, sd, 1.0)
    ybar = (G.T @ yv) / G.sum(0)
    alpha0 = np.log(ybar / (1 - ybar))                       # null model, closed form
    eta0 = G @ alpha0
    ll0 = float((yv * eta0 - np.logaddexp(0, eta0)).sum())
    y2 = yv[:, None]
    alpha = np.repeat(alpha0[:, None], n_words, axis=1)      # (S, W)
    beta = np.zeros(n_words)
    conv = np.zeros(n_words, dtype=bool)
    for _ in range(max_iter):
        eta = G @ alpha + beta * Z
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        r = y2 - p
        g_s, g_b = G.T @ r, (r * Z).sum(0)
        d, c, h = G.T @ w, G.T @ (w * Z), (w * Z * Z).sum(0)
        schur = h - (c * c / d).sum(0)
        db = np.clip((g_b - (c * g_s / d).sum(0)) / schur, -max_step, max_step)
        da = (g_s - c * db) / d
        alpha, beta = alpha + da, beta + db
        conv = (np.abs(db) < tol) & (np.abs(da).max(0) < tol)
        if conv.all():
            break
    eta = G @ alpha + beta * Z
    ll1 = (y2 * eta - np.logaddexp(0, eta)).sum(0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1 - p)
    d, c, h = G.T @ w, G.T @ (w * Z), (w * Z * Z).sum(0)
    se = np.sqrt(1.0 / (h - (c * c / d).sum(0)))
    out["slope"] = np.where(ok, beta / np.where(ok, sd, 1.0), 0.0)
    out["p"] = np.nan_to_num(np.where(ok, st.chi2.sf(np.maximum(2 * (ll1 - ll0), 0.0), 1), 1.0), nan=1.0)
    out["p_wald"] = np.where(ok, 2 * st.norm.sf(np.abs(beta / se)), 1.0)
    out["converged"] = conv & ok
    return out


def bh_q(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); q <= alpha exactly when bh_reject passes."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def bh_reject(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: which p-values pass a false discovery rate q."""
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = np.flatnonzero(passed).max() + 1 if passed.any() else 0
    out = np.zeros(m, dtype=bool)
    out[order[:k]] = True
    return out


def permute_within(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """y permuted among the members of each group (site)."""
    out = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = y[rng.permutation(idx)]
    return out


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, int), s))


def bootstrap_auroc(y: np.ndarray, score: np.ndarray, refs: dict[str, np.ndarray], n: int,
                    rng: np.random.Generator) -> dict:
    """Patient bootstrap of the AUROC, and paired differences to each reference.
    A reference is (n_patients, n_seeds): its AUROC is the mean of the seeds' AUROCs."""
    def ref_auc(R, idx):
        return np.mean([roc_auc_score(y[idx], R[idx, s]) for s in range(R.shape[1])])

    y = np.asarray(y, int)
    all_idx = np.arange(len(y))
    out = {"auroc": auroc(y, score), "boot": []}
    for name, R in refs.items():
        out[f"auroc_{name}"] = ref_auc(R, all_idx)
    diffs = {k: [] for k in refs}
    while len(out["boot"]) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        a = roc_auc_score(y[idx], score[idx])
        out["boot"].append(a)
        for name, R in refs.items():
            diffs[name].append(a - ref_auc(R, idx))
    boot = np.array(out.pop("boot"))
    out["ci95"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    for name, d in diffs.items():
        d = np.array(d)
        out[f"diff_{name}"] = out["auroc"] - out[f"auroc_{name}"]
        out[f"diff_{name}_ci95"] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    return out
