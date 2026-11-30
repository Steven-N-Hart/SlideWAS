"""X4.1: how widely is a whole-tile PQ string shared, as M and n_bits vary? Also holds `sharing`, which later steps
use.

FAISS PQ fitted on all 4,074,948 tiles (no subsample) for each (M, n_bits) of GRID. The
fit uses no phenotype; ER and the folds are only read to count which groups carry a string.
Reconstruction error is measured on a fixed sample of 200,000 tiles.

    $PY -m slidewas.steps.x4_census
"""
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, write_provenance
from slidewas.words import tile_strings

THREADS = 24
GRID = [  # (M, n_bits), by total bits; M divides 768; M = 1 (full-vector k-means) is left out
    (8, 1), (4, 2), (2, 4), (2, 5),
    (12, 1), (6, 2), (4, 3), (3, 4), (2, 6),
    (16, 1), (8, 2), (4, 4), (2, 8), (6, 3), (3, 6), (4, 5),
    (24, 1), (12, 2), (8, 3), (6, 4), (4, 6), (3, 8),
    (32, 1), (16, 2), (8, 4), (4, 8),
    (48, 1), (24, 2), (16, 3), (12, 4), (8, 6), (6, 8),
    (64, 1), (32, 2), (16, 4), (8, 8),
    (128, 1),
]


def sharing(ids, co, n_folds):
    """Share of tiles in strings by how widely the string is carried."""
    pat = co.patients
    n_pat = len(pat)
    y, fold = pat.y.to_numpy(), pat.outer_fold.to_numpy()
    nw = int(ids.max()) + 1
    cnt = np.bincount(ids, minlength=nw)
    share = cnt / len(ids)
    pair = np.unique(ids * n_pat + co.tile_patient.astype(np.int64))
    w, p = pair // n_pat, pair % n_pat
    carriers = np.bincount(w, minlength=nw)
    in_pos = np.bincount(w[y[p] == 1], minlength=nw) > 0
    in_neg = np.bincount(w[y[p] == 0], minlength=nw) > 0
    in_all = np.ones(nw, dtype=bool)
    for f in range(n_folds):
        in_all &= np.bincount(w[fold[p] == f], minlength=nw) > 0
    order = np.argsort(carriers)
    top = np.sort(share)[::-1]
    return {
        "strings_in_use": nw, "effective_strings": float(np.exp(-(share * np.log(share)).sum())),
        "tiles_singleton": float(share[cnt == 1].sum()),
        "tiles_shared_ge20_patients": float(share[carriers >= 20].sum()),
        "tiles_shared_ge100_patients": float(share[carriers >= 100].sum()),
        "tiles_in_both_ER_groups": float(share[in_pos & in_neg].sum()),
        "tiles_in_all_5_site_folds": float(share[in_all].sum()),
        "strings_ge20_patients": int((carriers >= 20).sum()),
        "median_patients_per_tile_string": int(carriers[order][np.searchsorted(np.cumsum(share[order]), 0.5)]),
        "top1_share": float(top[0]), "top10_share": float(top[:10].sum()),
    }


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, "x4_census")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"])
    n, d = x.shape
    sample = np.sort(seeds.rng("slidewas_x4_census_sample", cohort=cfg["cohort"]).choice(n, 200_000, replace=False))
    xs = x[sample]
    ssq = float(((xs - xs.mean(0)) ** 2).sum())
    rows = []
    for M, nbits in GRID:
        t0 = time.time()
        pq = faiss.ProductQuantizer(d, M, nbits)
        pq.cp.niter = cfg["pq"]["niter"]
        pq.cp.seed = seeds.seed("slidewas_x4_census_pq", cohort=cfg["cohort"], arm=f"m{M}b{nbits}") % (2 ** 31)
        pq.cp.max_points_per_centroid = 1_000_000_000      # every tile is used
        pq.train(x)
        codes = pq.compute_codes(x)
        rel_err = float(((pq.decode(codes[sample]) - xs) ** 2).sum()) / ssq
        ids, _ = tile_strings(codes)
        rows.append({"M": M, "nbits": nbits, "bits": M * nbits, "bytes": codes.shape[1], "rel_recon_err": rel_err,
                     **sharing(ids, co, cfg["n_folds"]), "seconds": time.time() - t0})
        print(rows[-1], flush=True)
    f = out / "census.tsv"
    pd.DataFrame(rows).to_csv(f, sep="\t", index=False)
    write_provenance(f, [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]],
                     {"step": "X4.1", "faiss": faiss.__version__, "threads": THREADS, "grid": GRID})


if __name__ == "__main__":
    main()
