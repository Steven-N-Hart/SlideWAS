"""Remap, entropy filter and the share table of the words; the strings (X4).

A tile's word packs its 16 class votes into an integer: bit j is 1 when the
codeword of part j is remapped to ER-positive.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def remap_table(codes: np.ndarray, tile_patient: np.ndarray, y: np.ndarray, train: np.ndarray,
                centroids: np.ndarray, tie_class: int = 1, weighting: str = "patient") -> tuple[np.ndarray, dict]:
    """The class (0/1) of each codeword of each part, from training tiles only.

    weighting "tile": the share of the class's tiles that have the codeword.
    weighting "patient" (the default): the mean over the class's patients of each patient's share of
    tiles with the codeword, so that every patient weighs the same.

    codes: (n_tiles, M) uint8; y: label of each patient (NaN allowed outside `train`);
    train: bool mask of patients; centroids: (M, K, d) codebook.
    """
    if weighting not in ("tile", "patient"):
        raise ValueError(f"Unknown weighting {weighting!r}.")
    M, K = centroids.shape[:2]
    in_train = train[tile_patient]
    tp = tile_patient[in_train]
    tile_y = y[tp].astype(np.int8)
    c = codes[in_train]
    n_pos, n_neg = int(tile_y.sum()), int((tile_y == 0).sum())
    n_p = len(train)
    pos_pat = train & (np.nan_to_num(y, nan=-1) == 1)
    neg_pat = train & (np.nan_to_num(y, nan=-1) == 0)
    table = np.empty((M, K), dtype=np.uint8)
    info = {"weighting": weighting, "n_train_tiles_pos": n_pos, "n_train_tiles_neg": n_neg,
            "n_train_patients_pos": int(pos_pat.sum()), "n_train_patients_neg": int(neg_pat.sum()),
            "empty_codewords": []}
    for j in range(M):
        if weighting == "tile":
            pos = np.bincount(c[tile_y == 1, j], minlength=K) / n_pos
            neg = np.bincount(c[tile_y == 0, j], minlength=K) / n_neg
        else:
            counts = np.bincount(tp.astype(np.int64) * K + c[:, j], minlength=n_p * K).reshape(n_p, K)
            shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
            pos, neg = shares[pos_pat].mean(0), shares[neg_pat].mean(0)
        cls = np.where(pos > neg, 1, np.where(pos < neg, 0, tie_class)).astype(np.uint8)
        empty = (pos == 0) & (neg == 0)
        if empty.any():
            seen = np.flatnonzero(~empty)
            d = ((centroids[j][empty][:, None, :] - centroids[j][seen][None, :, :]) ** 2).sum(-1)
            cls[empty] = cls[seen[d.argmin(1)]]
        info["empty_codewords"].append(int(empty.sum()))
        table[j] = cls
    return table, info


def tile_words(codes: np.ndarray, table: np.ndarray) -> np.ndarray:
    """The word (0..2^M-1) of every tile."""
    words = np.zeros(len(codes), dtype=np.uint32)
    for j in range(table.shape[0]):
        words |= table[j][codes[:, j]].astype(np.uint32) << j
    return words


def disagreeing(words: np.ndarray, M: int = 16) -> np.ndarray:
    """Votes of a tile that disagree with its majority: min(#positive, #negative)."""
    ones = np.zeros(len(words), dtype=np.uint8)
    for j in range(M):
        ones += ((words >> j) & 1).astype(np.uint8)
    return np.minimum(ones, M - ones)


def keep_mask(dis: np.ndarray, max_disagree: int | None, tile_patient: np.ndarray, n_patients: int) -> np.ndarray:
    """Tiles kept by a filter; a patient left without a tile keeps all its tiles."""
    if max_disagree is None:
        return np.ones(len(dis), dtype=bool)
    keep = dis <= max_disagree
    kept_per_patient = np.bincount(tile_patient[keep], minlength=n_patients)
    return keep | (kept_per_patient[tile_patient] == 0)


def share_table(words: np.ndarray, keep: np.ndarray, tile_patient: np.ndarray, n_patients: int,
                n_words: int = 1 << 16) -> sp.csr_matrix:
    """Patients x words: the share of the patient's kept tiles that have the word."""
    p, w = tile_patient[keep], words[keep]
    m = sp.coo_matrix((np.ones(len(p), dtype=np.float64), (p, w)), shape=(n_patients, n_words)).tocsr()
    m.sum_duplicates()
    totals = np.asarray(m.sum(1)).ravel()
    return sp.diags(1.0 / np.where(totals > 0, totals, 1)) @ m


def tile_strings(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X4. The whole code of a tile as one label (its string).

    Returns the string id of every tile (int64, 0..n_strings-1) and the code of each
    string id (n_strings, M) uint8. Ids are in the sort order of the codes."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    u, inv = np.unique(codes.view(np.dtype((np.void, codes.shape[1]))).ravel(), return_inverse=True)
    return inv.ravel().astype(np.int64), u.view(np.uint8).reshape(len(u), codes.shape[1])


def to_base64(code_rows: np.ndarray) -> list[str]:
    """The printable string of each code (one row of bytes), in base64."""
    import base64
    return [base64.b64encode(bytes(r)).decode("ascii") for r in np.asarray(code_rows, dtype=np.uint8)]


def string_shares(ids: np.ndarray, tile_patient: np.ndarray, n_patients: int, min_carriers: int):
    """X4.2. Patients x strings that at least `min_carriers` patients carry: the share of the
    patient's tiles with the string (over all its tiles). Also the kept string ids."""
    n_s = int(ids.max()) + 1
    pair = np.unique(ids * n_patients + tile_patient.astype(np.int64))
    carriers = np.bincount(pair // n_patients, minlength=n_s)
    kept = np.flatnonzero(carriers >= min_carriers)
    col = np.full(n_s, -1, dtype=np.int64)
    col[kept] = np.arange(len(kept))
    c = col[ids]
    m = c >= 0
    H = np.bincount(tile_patient[m].astype(np.int64) * len(kept) + c[m],
                    minlength=n_patients * len(kept)).reshape(n_patients, len(kept)).astype(np.float64)
    H /= np.bincount(tile_patient, minlength=n_patients)[:, None]
    return H, kept
