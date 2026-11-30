"""X4.2, X4.3, X4.5: SlideWAS on one shared string per tile.

For each M of FIT (8 bits per part): FAISS PQ on all tiles, no phenotype; the string of a tile
is its whole code. X4.5 (scale curve) runs on every M; X4.2-X4.3 (labels, scan, null,
replication, site control, association score: analyze() of X2) on the M of SCAN.

    $PY -m slidewas.steps.x4_strings
"""
import resource
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.steps.x2_codeword_swas import analyze
from slidewas.words import string_shares, tile_strings, to_base64

FIT = (2, 3, 4, 6, 8)
SCAN = (2, 3, 4)          # 2 bytes is the primary
NBITS = 8
THREADS = 24
CURVE_PATIENTS = (25, 50, 100, 200, 400, 800)
CURVE_DRAWS = 5


def scale_curve(ids, co, cfg, M):
    """Sharing against the number of patients, codebook fixed: patient subsamples."""
    n_pat = len(co.patients)
    tp = co.tile_patient.astype(np.int64)
    rows = []
    for n_sub in (*CURVE_PATIENTS, n_pat):
        for d in range(CURVE_DRAWS if n_sub < n_pat else 1):
            rng = seeds.rng("slidewas_x4_curve", cohort=cfg["cohort"], arm=f"m{M}", budget=seeds.budget(count=n_sub), draw=d)
            chosen = np.zeros(n_pat, dtype=bool)
            chosen[rng.choice(n_pat, n_sub, replace=False)] = True
            m = chosen[tp]
            i, p = ids[m], tp[m]
            pair = np.unique(i * n_pat + p)
            carriers = np.bincount(pair // n_pat, minlength=int(ids.max()) + 1)
            c = carriers[i]
            rows.append({"bytes": M, "patients": n_sub, "draw": d, "tiles": int(m.sum()),
                         "tiles_shared_ge2": float((c >= 2).mean()), "tiles_shared_ge20": float((c >= 20).mean()),
                         "tiles_shared_ge2pct": float((c >= max(2, 0.02 * n_sub)).mean())})
    return rows


def scan_strings(cfg, co, ids, u, d, codes_file, extra, arm, step, tag):
    """X4.2-X4.3 on one string vocabulary: labels (strings that >= min_carriers patients carry),
    strings.tsv, string_id.npy, check.json, then analyze() of X2 (scan, null, replication, score)."""
    H, kept = string_shares(ids, co.tile_patient, len(co.patients), cfg["scan"]["min_carriers"])
    n_tiles = np.bincount(ids, minlength=len(u))
    strings = pd.DataFrame({"idx": np.arange(len(kept)), "string_id": kept, "string": to_base64(u[kept]),
                            "code": [" ".join(map(str, r)) for r in u[kept]], "tiles": n_tiles[kept],
                            "patients": (H > 0).sum(0)})
    strings.to_csv(d / "strings.tsv", sep="\t", index=False)
    write_provenance(d / "strings.tsv", [codes_file], extra)
    np.save(d / "string_id.npy", ids.astype(np.uint32))
    write_provenance(d / "string_id.npy", [codes_file], extra)
    write_json(d / "check.json", {
        "M": tag, "strings_in_use": len(u), "labels_ge_min_carriers": len(kept),
        "tiles_in_labels": float(n_tiles[kept].sum() / len(ids)),
        "patients_min_share_in_labels": float(H.sum(1).min()),
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}, [codes_file], extra)
    analyze(cfg, co, H, d, [codes_file], arm=arm, per_part=len(kept) + 1, step=step)


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, "x4_strings")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"])
    inputs = [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]]
    curve = []
    for M in FIT:
        d = out / f"m{M}"
        d.mkdir()
        seed = seeds.seed("slidewas_x4_pq", cohort=cfg["cohort"], arm=f"m{M}b{NBITS}")
        pq = faiss.ProductQuantizer(cfg["dim"], M, NBITS)
        pq.cp.niter = cfg["pq"]["niter"]
        pq.cp.seed = seed % (2 ** 31)
        pq.cp.max_points_per_centroid = 1_000_000_000      # every tile is used
        t0 = time.time()
        pq.train(x)
        codes = pq.compute_codes(x)
        centroids = faiss.vector_to_array(pq.centroids).reshape(M, 1 << NBITS, cfg["dim"] // M)
        print(f"M={M}: PQ in {time.time() - t0:.0f} s", flush=True)
        extra = {"step": "X4.2", "M": M, "nbits": NBITS, "seed": seed, "faiss": faiss.__version__, "threads": THREADS}
        for name, arr in (("codes", codes), ("centroids", centroids)):
            np.save(d / f"{name}.npy", arr)
            write_provenance(d / f"{name}.npy", inputs, extra)
        ids, u = tile_strings(codes)
        curve += scale_curve(ids, co, cfg, M)
        if M not in SCAN:
            continue
        scan_strings(cfg, co, ids, u, d, d / "codes.npy", extra, arm=f"x4_strings_m{M}", step=f"X4 M={M}", tag=M)
    f = out / "scale_curve.tsv"
    pd.DataFrame(curve).to_csv(f, sep="\t", index=False)
    write_provenance(f, inputs, {"step": "X4.5"})


if __name__ == "__main__":
    main()
