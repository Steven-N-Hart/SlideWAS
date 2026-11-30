"""X8. Coverage of a code, and the purity of its strings in another encoder's space (numpy only).

Folds follow the scan: for outer fold k the training patients are the labelled patients of the three
folds other than k and k + 1 (`Cohort.train_mask`); the test patients are the labelled patients of fold k.
"""
from __future__ import annotations

import numpy as np


def effective_strings(ids: np.ndarray) -> float:
    """exp(entropy) of the share of tiles in each string, as in the X4 census."""
    share = np.bincount(ids) / len(ids)
    share = share[share > 0]
    return float(np.exp(-(share * np.log(share)).sum()))


def owner_rows(conch_xy: np.ndarray, size: int, ref_xy: np.ndarray, ref_size: int) -> np.ndarray:
    """For each referee tile of one slide, the row of the CONCH tile that holds its centre, or -1.

    conch_xy: (n, 2) level-0 corners of the CONCH tiles, on one grid of step `size`; ref_xy likewise
    for the referee tiles of side `ref_size` (level 0)."""
    conch_xy = np.asarray(conch_xy, dtype=np.int64)
    ref_xy = np.asarray(ref_xy, dtype=np.int64)
    if len(conch_xy) == 0 or len(ref_xy) == 0:
        return np.full(len(ref_xy), -1, dtype=np.int64)
    origin = conch_xy[0] % size
    if ((conch_xy - origin) % size).any():
        raise ValueError("The CONCH tiles are not on one grid.")
    cell = (conch_xy - origin) // size
    centre = (ref_xy + ref_size // 2 - origin) // size
    span = int(max(cell.max(), centre.max()) + 2)
    key = cell[:, 0] * span + cell[:, 1]
    rkey = centre[:, 0] * span + centre[:, 1]
    order = np.argsort(key)
    pos = np.searchsorted(key[order], rkey)
    pos = np.minimum(pos, len(key) - 1)
    hit = key[order][pos] == rkey
    return np.where(hit, order[pos], -1)


def group_mean(x: np.ndarray, owner: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the rows of x by owner (0..n-1; -1 is left out), and the count per owner."""
    keep = owner >= 0
    o = owner[keep]
    order = np.argsort(o, kind="stable")
    o = o[order]
    out = np.zeros((n, x.shape[1]), dtype=np.float64)
    cnt = np.bincount(o, minlength=n)
    if len(o):
        starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
        out[o[starts]] = np.add.reduceat(np.asarray(x[keep][order]), starts, axis=0, dtype=np.float64)
    out[cnt > 0] /= cnt[cnt > 0, None]
    return out, cnt


def carriers_by_fold(ids, tile_patient, patient_fold, labelled, n_folds=5) -> np.ndarray:
    """(n_strings, n_folds): labelled patients of each fold that carry each string."""
    n_pat = len(patient_fold)
    pair = np.unique(ids.astype(np.int64) * n_pat + tile_patient.astype(np.int64))
    w, p = pair // n_pat, pair % n_pat
    ns = int(ids.max()) + 1
    car = np.zeros((ns, n_folds), dtype=np.int64)
    for f in range(n_folds):
        m = labelled[p] & (patient_fold[p] == f)
        car[:, f] = np.bincount(w[m], minlength=ns)
    return car


def tile_fold(tile_patient, patient_fold, labelled) -> np.ndarray:
    """The outer fold of each tile of a labelled patient; -1 for the tiles of unlabelled patients."""
    f = np.where(labelled, np.nan_to_num(patient_fold, nan=-1), -1).astype(np.int64)
    return f[tile_patient]


def train_count(per_fold: np.ndarray, rows: np.ndarray, k: np.ndarray, n_folds=5) -> np.ndarray:
    """Sum over the three training folds of outer fold k, for each (row, k)."""
    return per_fold[rows].sum(1) - per_fold[rows, k] - per_fold[rows, (k + 1) % n_folds]


def covered(ids, tfold, car, bar, n_folds=5) -> np.ndarray:
    """A test tile is covered if its string has >= bar labelled carriers in the training folds of its
    fold (the scan's bar). bar: an int, or one value per fold. Tiles with tfold -1 are not covered."""
    bar = np.broadcast_to(np.asarray(bar), (n_folds,))
    lab = tfold >= 0
    k = np.where(lab, tfold, 0)
    return lab & (train_count(car, ids, k, n_folds) >= bar[k])


def patient_mean(values, mask, tile_patient, n_patients) -> np.ndarray:
    """Mean of values over the masked tiles of each patient; NaN for a patient without one."""
    tp = tile_patient[mask]
    s = np.bincount(tp, weights=values[mask], minlength=n_patients)
    n = np.bincount(tp, minlength=n_patients)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def fold_sums(E, ids, tfold, has, n_strings, n_folds=5, chunk=100_000):
    """Sums (n_folds, n_strings, d) and counts (n_folds, n_strings) of the rows of E over the labelled
    tiles that have a referee embedding. E is read in row order (it may be a memory map)."""
    d = E.shape[1]
    sums = np.zeros((n_folds * n_strings, d), dtype=np.float64)
    cnt = np.zeros(n_folds * n_strings, dtype=np.int64)
    for i in range(0, len(ids), chunk):
        sl = slice(i, i + chunk)
        m = has[sl] & (tfold[sl] >= 0)
        if not m.any():
            continue
        key = tfold[sl][m] * n_strings + ids[sl][m]
        x = np.asarray(E[sl], dtype=np.float64)[m]
        order = np.argsort(key, kind="stable")
        key = key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        sums[key[starts]] += np.add.reduceat(x[order], starts, axis=0)
        cnt += np.bincount(key, minlength=n_folds * n_strings)
    return sums.reshape(n_folds, n_strings, d), cnt.reshape(n_folds, n_strings)


def purity_scores(E, ids, tfold, cov, has, sums, cnt, n_folds=5, chunk=25_000) -> np.ndarray:
    """For each covered test tile with a referee embedding: the cosine between its embedding and the mean
    of its string's training tiles, both centred on the training mean of its fold. NaN elsewhere."""
    tot, ntot = sums.sum(0), cnt.sum(0)
    fold_tot, fold_n = sums.sum(1), cnt.sum(1)
    mu = np.stack([(fold_tot.sum(0) - fold_tot[k] - fold_tot[(k + 1) % n_folds])
                   / (fold_n.sum() - fold_n[k] - fold_n[(k + 1) % n_folds]) for k in range(n_folds)])
    out = np.full(len(ids), np.nan, dtype=np.float32)
    for i in range(0, len(ids), chunk):
        sl = slice(i, i + chunk)
        m = cov[sl] & has[sl]
        if not m.any():
            continue
        s, k = ids[sl][m], tfold[sl][m]
        k1 = (k + 1) % n_folds
        n = ntot[s] - cnt[k, s] - cnt[k1, s]
        c = (tot[s] - sums[k, s] - sums[k1, s]) / np.maximum(n, 1)[:, None] - mu[k]
        e = np.asarray(E[sl], dtype=np.float64)[m] - mu[k]
        cos = (e * c).sum(1) / (np.linalg.norm(e, axis=1) * np.linalg.norm(c, axis=1))
        cos[n == 0] = np.nan
        idx = np.flatnonzero(m) + i
        out[idx] = cos
    return out


def paired_boot(P: np.ndarray, rng, n_boot=2000) -> np.ndarray:
    """(n_boot, n_codes) means over patients drawn with replacement, the same draws for every code.
    P: (n_patients, n_codes), NaN where a patient has no covered tile."""
    n = len(P)
    out = np.empty((n_boot, P.shape[1]))
    for b in range(n_boot):
        out[b] = np.nanmean(P[rng.integers(0, n, n)], axis=0)
    return out


def pick(purity, boot, eff, candidate, seed_noise):
    """X8 rule, one referee. P is the purest candidate; the pick is the candidate with the fewest
    effective strings among those not below P beyond noise (the 95 % paired interval of P minus it
    includes 0, or the difference is below twice the seed noise). Returns (pick, P, the tied set)."""
    idx = np.flatnonzero(candidate)
    P = int(idx[np.nanargmax(purity[idx])])
    tied = [int(c) for c in idx
            if np.percentile(boot[:, P] - boot[:, c], 2.5) <= 0 or purity[P] - purity[c] < 2 * seed_noise]
    return min(tied, key=lambda c: eff[c]), P, tied
