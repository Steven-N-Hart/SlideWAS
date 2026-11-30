"""X5. Feature partitions for a 2-byte code, and phenotype-free measures of a code.

CAPQ: average linkage on 1 - |r| between features groups correlated features into parts. Ported
without the original CAPQ code's sampling, row filter, variance filter or per-part scaling.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

CHUNK = 500_000


def correlation(x: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """Exact Pearson correlation of the columns of x over every row, accumulated in float64."""
    n, d = x.shape
    g = np.zeros((d, d))
    s = np.zeros(d)
    for i in range(0, n, chunk):
        c = x[i:i + chunk].astype(np.float64)
        g += c.T @ c
        s += c.sum(0)
    mu = s / n
    cov = g / n - np.outer(mu, mu)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def capq_parts(corr: np.ndarray, M: int, how: str = "tree") -> list[np.ndarray]:
    """Column indices of the M parts.

    how "tree": cut the average-linkage tree of 1 - |r| into M clusters (CAPQ as written).
    how "leaf": order the columns by the leaves of the same tree, then M equal-width runs.
    """
    dist = np.maximum(1 - np.abs(corr), 0)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    z = linkage(squareform(dist, checks=False), method="average")
    if how == "tree":
        lab = fcluster(z, M, criterion="maxclust")
        parts = [np.flatnonzero(lab == k) for k in np.unique(lab)]
        if len(parts) != M:
            raise ValueError(f"The tree cut gave {len(parts)} parts, not {M}.")
        return sorted(parts, key=len, reverse=True)
    if how == "leaf":
        return [np.sort(p) for p in np.array_split(leaves_list(z), M)]
    raise ValueError(f"Unknown partition {how!r}.")


def contiguous_parts(d: int, M: int) -> list[np.ndarray]:
    """The parts of FAISS PQ: M contiguous runs of d / M columns."""
    return np.array_split(np.arange(d), M)


def corr_within_between(corr: np.ndarray, parts: list[np.ndarray]) -> tuple[float, float]:
    """Mean |r| of the pairs of distinct columns in one part, and of the pairs across parts."""
    a = np.abs(corr)
    lab = np.empty(len(a), dtype=np.int64)
    for k, p in enumerate(parts):
        lab[p] = k
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(a), dtype=bool)
    return float(a[same & off].mean()), float(a[~same].mean()) if (~same).any() else float("nan")


def recon_sse(x: np.ndarray, parts: list[np.ndarray], codes: np.ndarray, centroids: list[np.ndarray],
              rows: np.ndarray | None = None, chunk: int = CHUNK) -> float:
    """Squared error of the reconstruction: part j of a tile is centroids[j][codes[:, j]]."""
    idx = np.arange(len(x)) if rows is None else rows
    sse = 0.0
    for i in range(0, len(idx), chunk):
        r = idx[i:i + chunk]
        for j, p in enumerate(parts):
            sse += float(((x[r][:, p] - centroids[j][codes[r, j]]) ** 2).sum(dtype=np.float64))
    return sse


def total_ss(x: np.ndarray, rows: np.ndarray | None = None, chunk: int = CHUNK) -> float:
    """Sum of squares about the column means (of `rows` when given)."""
    idx = np.arange(len(x)) if rows is None else rows
    s = np.zeros(x.shape[1])
    q = 0.0
    for i in range(0, len(idx), chunk):
        c = x[idx[i:i + chunk]].astype(np.float64)
        s += c.sum(0)
        q += float((c * c).sum())
    return q - float(s @ s) / len(idx)


def string_r2(x: np.ndarray, ids: np.ndarray, chunk: int = CHUNK) -> float:
    """Share of the variance of the tiles explained by their string (one-way ANOVA R^2).

    1 - (sum of squares of each tile about the mean of its string) / (sum about the grand mean).
    It is the purity of the strings, and at least 1 - relative reconstruction error."""
    n, d = x.shape
    n_s = int(ids.max()) + 1
    sums = np.zeros((n_s, d))
    q = 0.0
    for i in range(0, n, chunk):
        c = x[i:i + chunk].astype(np.float64)
        m = sp.csr_matrix((np.ones(len(c)), (ids[i:i + chunk], np.arange(len(c)))), shape=(n_s, len(c)))
        sums += m @ c
        q += float((c * c).sum())
    cnt = np.bincount(ids, minlength=n_s)
    tot = sums.sum(0)
    sst = q - float(tot @ tot) / n
    within = q - float(((sums ** 2).sum(1)[cnt > 0] / cnt[cnt > 0]).sum())
    return 1 - within / sst
