"""X6: OPQ against PQ at the same sharing, not the same bits. No phenotype is used.

X5 found that 2-byte OPQ keeps 6 points more variance than 2-byte PQ but shares less (92 % against
98 % of tiles in strings that >= 20 patients carry). Here both run at M = 2 with 4 to 8 bits per part,
so that each traces a curve of variance kept against sharing.

  pq_b{n}   FAISS PQ on the contiguous halves (n = 8 uses the X4.2 seed: it reproduces the scanned strings)
  opq_b{n}  the X5 OPQ rotation (fitted for 8 bits, on all tiles), then FAISS PQ with n bits per part.
            The rotation is not refitted for n < 8; that can only favour PQ.
Every codebook is fitted on all 4,074,948 tiles (k-means, 25 iterations).

Decision rule. The matched point is 2-byte PQ (X4.2): sharing s0 = 0.9832, variance kept v0 = 0.6160.
Take the opq_b{n} with the most bits whose share of tiles in strings that >= 20 patients carry is
>= s0 - 0.005. OPQ earns the scan of X4.3 only if that code keeps >= v0 + 0.02 of the variance. The
curves are also interpolated at s0, for the report only.

    $PY -m slidewas.steps.x6_opq_frontier
"""
import json
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.quantize import CHUNK, string_r2, total_ss
from slidewas.steps.x4_census import sharing
from slidewas.steps.x5_capq import peak_gb
from slidewas.words import tile_strings

M, THREADS, ALL = 2, 24, 1_000_000_000
NBITS = (4, 5, 6, 7, 8)
S0, V0, TOL, GAIN = 0.9832, 0.6160, 0.005, 0.02


def fit_pq(x, nbits, seed, niter):
    pq = faiss.ProductQuantizer(x.shape[1], M, nbits)
    pq.cp.niter = niter
    pq.cp.seed = seed % (2 ** 31)
    pq.cp.max_points_per_centroid = ALL
    pq.train(x)
    return pq, pq.compute_codes(x)


def decode_sse(x, pq, codes, chunk=CHUNK):
    sse = 0.0
    for i in range(0, len(x), chunk):
        sse += float(((x[i:i + chunk] - pq.decode(codes[i:i + chunk])) ** 2).sum(dtype=np.float64))
    return sse


def at_sharing(df, s):
    """Variance kept at sharing s, linear between the two codes of the curve that bracket s."""
    d = df.sort_values("tiles_shared_ge20_patients")
    sh, v = d.tiles_shared_ge20_patients.to_numpy(), d.variance_kept.to_numpy()
    return float(np.interp(s, sh, v)) if sh[0] <= s <= sh[-1] else float("nan")


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, "x6_opq_frontier")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"])
    niter = cfg["pq"]["niter"]
    inputs = [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]]
    rot_file = step_dir(cfg, "x5_capq") / "opq_rotation.npy"
    rot = np.load(rot_file)
    xr = np.empty_like(x)
    for i in range(0, len(x), CHUNK):
        xr[i:i + CHUNK] = x[i:i + CHUNK] @ rot.T
    spaces = {"pq": (x, total_ss(x)), "opq": (xr, total_ss(xr))}
    rows = []
    for kind, (z, sst) in spaces.items():
        for nb in NBITS:
            name = f"{kind}_b{nb}"
            if kind == "pq" and nb == 8:
                seed = seeds.seed("slidewas_x4_pq", cohort=cfg["cohort"], arm=f"m{M}b8")
            elif kind == "opq" and nb == 8:
                seed = seeds.seed("slidewas_x5_capq", cohort=cfg["cohort"], arm="opq")
            else:
                seed = seeds.seed("slidewas_x6_frontier", cohort=cfg["cohort"], arm=name)
            t0 = time.time()
            pq, codes = fit_pq(z, nb, seed, niter)
            ids, _ = tile_strings(codes)
            row = {"code": name, "kind": kind, "nbits": nb, "bits": M * nb, "seed": seed,
                   "variance_kept": 1 - decode_sse(z, pq, codes) / sst, "string_r2": string_r2(z, ids),
                   **sharing(ids, co, cfg["n_folds"]), "seconds": time.time() - t0, "peak_rss_gb": peak_gb()}
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            np.save(out / f"codes_{name}.npy", codes)
            write_provenance(out / f"codes_{name}.npy", inputs + ([rot_file] if kind == "opq" else []),
                             {"step": "X6", "code": name, "M": M, "nbits": nb, "seed": seed})
    del xr
    df = pd.DataFrame(rows)
    f = out / "frontier.tsv"
    df.to_csv(f, sep="\t", index=False)
    write_provenance(f, inputs + [rot_file], {"step": "X6", "faiss": faiss.__version__, "threads": THREADS})

    opq = df[df.kind == "opq"]
    ok = opq[opq.tiles_shared_ge20_patients >= S0 - TOL]
    best = ok.sort_values("bits").iloc[-1] if len(ok) else None
    verdict = {
        "matched_point": {"sharing": S0, "variance_kept": V0},
        "chosen_opq": None if best is None else best.code,
        "chosen_sharing": None if best is None else float(best.tiles_shared_ge20_patients),
        "chosen_variance_kept": None if best is None else float(best.variance_kept),
        "gain": None if best is None else float(best.variance_kept - V0),
        "earns_scan": bool(best is not None and best.variance_kept >= V0 + GAIN),
        "interpolated_at_s0": {k: at_sharing(df[df.kind == k], S0) for k in ("pq", "opq")},
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    write_provenance(out / "verdict.json", inputs, {"step": "X6"})
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
