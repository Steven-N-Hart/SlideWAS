"""X9. An exact test of each string's patient shares against ER: permutation of ER within site.

For a column x of X (one value per patient), T = the sum of x over the ER-positive patients. When ER is permuted
within site, the mean and variance of T are known exactly, so z = (T - E T) / sd T puts all columns on one scale.
The null distribution of z comes from the permutations themselves: the test is exact, whatever the shape of x.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def site_index(site) -> np.ndarray:
    """0..S-1 for each patient's site."""
    return np.unique(np.asarray(site), return_inverse=True)[1]


def site_ranks(X: np.ndarray, site: np.ndarray) -> np.ndarray:
    """The ranks of each column within site (ties averaged), times 1 / (n_site + 1): van Elteren's weights."""
    X = np.asarray(X, dtype=np.float64)
    R = np.empty_like(X)
    for s in np.unique(site):
        m = site == s
        R[m] = rankdata(X[m], axis=0) / (m.sum() + 1)
    return R


def null_moments(X: np.ndarray, y: np.ndarray, site: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and sd of T = y @ X when y is permuted within site: in each site, the sum of x over
    k positives drawn without replacement from n patients has variance k (n - k) / (n - 1) * var(x)."""
    X = np.asarray(X, dtype=np.float64)
    E = np.zeros(X.shape[1])
    V = np.zeros(X.shape[1])
    for s in np.unique(site):
        m = site == s
        n, k = int(m.sum()), int(y[m].sum())
        mu = X[m].mean(0)
        E += k * mu
        if n > 1:
            V += k * (n - k) / (n - 1) * ((X[m] - mu) ** 2).mean(0)
    return E, np.sqrt(V)


def stratified_difference(X: np.ndarray, y: np.ndarray, site: np.ndarray) -> np.ndarray:
    """Mean of x in positives minus negatives within each site, averaged with Mantel-Haenszel weights
    k (n - k) / n. Sites with one class carry no weight."""
    num = np.zeros(X.shape[1])
    den = 0.0
    for s in np.unique(site):
        m = site == s
        n, k = int(m.sum()), int(y[m].sum())
        if 0 < k < n:
            w = k * (n - k) / n
            num += w * (X[m][y[m] == 1].mean(0) - X[m][y[m] == 0].mean(0))
            den += w
    return num / den if den else np.full(X.shape[1], np.nan)


def general_moments(X: np.ndarray, y: np.ndarray, site: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X12. Exact mean and sd of T = y @ X when any y (a residual, a rank, a score) is permuted within site:
    in each site, E = n ybar xbar and Var = sum (y - ybar)^2 sum (x - xbar)^2 / (n - 1). For a binary y this is
    `null_moments`."""
    X = np.asarray(X, dtype=np.float64)
    E = np.zeros(X.shape[1])
    V = np.zeros(X.shape[1])
    for s in np.unique(site):
        m = site == s
        n = int(m.sum())
        ys, mu = y[m], X[m].mean(0)
        E += n * ys.mean() * mu
        if n > 1:
            V += ((ys - ys.mean()) ** 2).sum() * ((X[m] - mu) ** 2).sum(0) / (n - 1)
    return E, np.sqrt(V)


def perm_test(X, y, site, B: int, seed: int, blocks=None, device: str = "cpu", batch: int = 2000,
              rtol: float = 1e-9, moments=None, keep_max: bool = True) -> dict:
    """Permute y within site B times (torch, on `device`); the same draws for every column.
    `moments`: the exact null mean and sd of y @ X (default `null_moments`, binary y; X12 passes `general_moments`).
    `keep_max=False` drops the largest |z_b| of each draw (8 bytes per draw and block on the host; X13.2 runs 4e9
    draws): `max_abs` is then None and `p_values` gives no `p_fwer`.

    Returns z (observed; NaN where sd T = 0), the counts of draws with |z_b| >= |z|, z_b >= z and z_b <= z,
    and, for each block of columns (a list of slices; default all), the largest |z_b| of each draw.
    Columns with sd T = 0 have z_b = 0 in every draw. Ties are counted with a relative tolerance."""
    import torch

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sidx = site_index(site)
    order = np.argsort(sidx, kind="stable")
    X, y, sidx = X[order], y[order], sidx[order]
    E, sd = (moments or null_moments)(X, y, sidx)
    ok = sd > 0
    blocks = blocks or [slice(0, X.shape[1])]
    dev = torch.device(device)
    Xt = torch.from_numpy(X).to(dev)
    Et = torch.from_numpy(E).to(dev)
    St = torch.from_numpy(np.where(ok, sd, np.inf)).to(dev)
    yt = torch.from_numpy(y).to(dev)
    z = (yt @ Xt - Et) / St
    az = z.abs()
    tol = rtol * (1 + az)
    key = torch.from_numpy(sidx.astype(np.float64)).to(dev)
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed) % (2 ** 63))
    W = X.shape[1]
    ge_abs = torch.zeros(W, dtype=torch.int64, device=dev)
    ge = torch.zeros(W, dtype=torch.int64, device=dev)
    le = torch.zeros(W, dtype=torch.int64, device=dev)
    maxes = []
    done = 0
    while done < B:
        b = min(batch, B - done)
        perm = (key + torch.rand(b, len(y), generator=g, device=dev, dtype=torch.float64)).argsort(dim=1)
        Z = (yt[perm] @ Xt - Et) / St
        A = Z.abs()
        ge_abs += (A >= az - tol).sum(0)
        ge += (Z >= z - tol).sum(0)
        le += (Z <= z + tol).sum(0)
        if keep_max:
            maxes.append(torch.stack([A[:, blk].max(1).values for blk in blocks], 1).cpu().numpy())
        done += b
    zo = z.cpu().numpy()
    zo[~ok] = np.nan
    return {"z": zo, "ge_abs": ge_abs.cpu().numpy(), "ge": ge.cpu().numpy(), "le": le.cpu().numpy(),
            "max_abs": np.concatenate(maxes) if keep_max else None, "B": B, "blocks": blocks}


def p_values(res: dict) -> dict:
    """Monte Carlo p, (1 + count) / (B + 1): two-sided by |z| (`p`), one-sided (`p_upper`, `p_lower`), and twice
    the one-sided p (`p_two`, the X9 rule); and, when the draws' maxima were kept, the
    Westfall-Young single-step max-|z| adjusted p of each column within its block (`p_fwer`)."""
    B = res["B"]
    nan = np.isnan(res["z"])
    out = {"p": np.where(nan, 1.0, (1 + res["ge_abs"]) / (B + 1)), "p_upper": (1 + res["ge"]) / (B + 1),
           "p_lower": (1 + res["le"]) / (B + 1)}
    # X9: twice the one-sided p in the observed direction (right for skewed nulls)
    out["p_two"] = np.where(nan, 1.0, np.minimum(1.0, 2 * np.minimum(out["p_upper"], out["p_lower"])))
    if res["max_abs"] is None:
        return out
    az = np.nan_to_num(np.abs(res["z"]), nan=0.0)
    p_fwer = np.ones(len(az))
    for j, blk in enumerate(res["blocks"]):
        mx = np.sort(res["max_abs"][:, j])
        a = az[blk]
        n_ge = B - np.searchsorted(mx, a - 1e-9 * (1 + a), side="left")
        p_fwer[blk] = (1 + n_ge) / (B + 1)
    p_fwer[nan] = 1.0
    out["p_fwer"] = p_fwer
    return out


def by_reject(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Yekutieli: BH at q / sum(1/i), valid under any dependence."""
    from slidewas.stats import bh_reject
    m = len(p)
    return bh_reject(p, q / np.sum(1.0 / np.arange(1, m + 1))) if m else np.zeros(0, dtype=bool)
