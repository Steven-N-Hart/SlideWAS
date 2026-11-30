"""X11: agreement of two tile scores within each patient, and the share of a score that site explains."""
from __future__ import annotations

import numpy as np


def group_ranks(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The rank of each value within its group (1 = smallest; ties get their mean rank)."""
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g)
    n = len(x)
    if n == 0:
        return np.zeros(0)
    order = np.lexsort((x, g))
    xs, gs = x[order], g[order]
    new_group = np.r_[True, gs[1:] != gs[:-1]]
    starts = np.flatnonzero(new_group)
    pos = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n])) + 1.0
    run = np.cumsum(np.r_[True, new_group[1:] | (xs[1:] != xs[:-1])]) - 1
    mean_pos = np.bincount(run, pos) / np.bincount(run)
    r = np.empty(n)
    r[order] = mean_pos[run]
    return r


def group_pearson(a: np.ndarray, b: np.ndarray, g: np.ndarray, n_groups: int) -> np.ndarray:
    """The Pearson correlation of a and b within each group 0..n_groups-1 (NaN for a group with < 3 values or no
    spread). Given within-group ranks, it is the Spearman correlation."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    n = np.bincount(g, minlength=n_groups).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = np.bincount(g, a, n_groups) / n, np.bincount(g, b, n_groups) / n
        da, db = a - ma[g], b - mb[g]
        cov = np.bincount(g, da * db, n_groups)
        va, vb = np.bincount(g, da * da, n_groups), np.bincount(g, db * db, n_groups)
        r = cov / np.sqrt(va * vb)
    r[(n < 3) | (va <= 0) | (vb <= 0)] = np.nan
    return r


def top_share(ra: np.ndarray, rb: np.ndarray, g: np.ndarray, n_groups: int, frac: float = 0.1) -> np.ndarray:
    """Share of the top `frac` of a group's values under ranks ra that are also in the top under rb (ranks within
    group, 1 = smallest, no ties)."""
    n = np.bincount(g, minlength=n_groups)
    k = np.ceil(frac * n).astype(int)
    cut = (n - k)[g]
    both = np.bincount(g, ((ra > cut) & (rb > cut)).astype(float), n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = both / k
    out[k == 0] = np.nan
    return out


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    return float(e @ e)


def partial_r2_site(score: np.ndarray, y: np.ndarray, site: np.ndarray) -> float:
    """(RSS of rank ~ label - RSS of rank ~ label + site) / RSS of rank ~ label, the score ranked first."""
    from scipy.stats import rankdata
    r = rankdata(score)
    y = np.asarray(y, dtype=np.float64)
    base = np.column_stack([np.ones(len(r)), y])
    s = np.unique(site, return_inverse=True)[1]
    D = np.eye(s.max() + 1)[s][:, 1:]
    rss0 = _rss(base, r)
    return (rss0 - _rss(np.hstack([base, D]), r)) / rss0 if rss0 > 0 else np.nan
