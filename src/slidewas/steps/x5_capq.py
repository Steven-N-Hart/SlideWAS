"""X5: does a better feature partition make better 2-byte strings? No phenotype is used.

Five 2-byte codes (M = 2 parts, 8 bits each), every one fitted on all 4,074,948 tiles:
  pq         the X4.2 strings that were scanned (stored codes, not refitted)
  pq_seed2   FAISS PQ again with the census seed: reproduces the census row; seed-to-seed noise
  capq_tree  CAPQ as written: average linkage on 1 - |r| (exact, all tiles), tree cut at 2 parts
  capq_leaf  the same tree, columns in leaf order, cut into 2 equal halves
  opq        FAISS OPQ rotation (all tiles in the rotation fit), then PQ as X4.2 on the rotated tiles
Per part, k-means with 256 centres, 25 iterations, every tile (as X4.2).

Measures: variance kept (1 - relative reconstruction error, all tiles; also on the census sample),
string purity (one-way ANOVA R^2 of the tile on its string), the sharing of X4.1, and mean |r|
within and between parts.

Decision rule: a partition earns the SlideWAS scan of X4.3 only if (a) its variance kept on all tiles
is at least 0.02 above pq AND above pq by more than twice |pq - pq_seed2|, and (b) at least 95 % of its
tiles are in strings that >= 20 patients carry. Otherwise CAPQ (and OPQ) are not used for the 2-byte
strings.

    $PY -m slidewas.steps.x5_capq
"""
import json
import resource
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.quantize import (capq_parts, contiguous_parts, corr_within_between, correlation, recon_sse,
                               string_r2, total_ss)
from slidewas.steps.x4_census import sharing
from slidewas.words import tile_strings

M, NBITS, THREADS = 2, 8, 24
ALL = 1_000_000_000          # max_points_per_centroid: every tile is used


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def kmeans_parts(x, parts, seed, niter):
    """k-means with 2^NBITS centres in each part, on every tile. Returns codes and centroids."""
    codes = np.empty((len(x), len(parts)), dtype=np.uint8)
    cents = []
    for j, p in enumerate(parts):
        xp = np.ascontiguousarray(x[:, p])
        km = faiss.Kmeans(len(p), 1 << NBITS, niter=niter, seed=seed, max_points_per_centroid=ALL)
        km.train(xp)
        codes[:, j] = km.index.search(xp, 1)[1].ravel()
        cents.append(km.centroids.copy())
        del xp
    return codes, cents


def faiss_pq(x, seed, niter):
    pq = faiss.ProductQuantizer(x.shape[1], M, NBITS)
    pq.cp.niter = niter
    pq.cp.seed = seed % (2 ** 31)
    pq.cp.max_points_per_centroid = ALL
    pq.train(x)
    cents = faiss.vector_to_array(pq.centroids).reshape(M, 1 << NBITS, x.shape[1] // M)
    return pq.compute_codes(x), list(cents)


def measure(name, x, parts, codes, cents, corr, co, cfg, sample, sst_all, sst_sample, seconds):
    ids, _ = tile_strings(codes)
    rel = recon_sse(x, parts, codes, cents) / sst_all
    rel_s = recon_sse(x, parts, codes, cents, rows=sample) / sst_sample
    w, b = corr_within_between(corr, parts) if corr is not None else (np.nan, np.nan)
    row = {"code": name, "widths": "+".join(str(len(p)) for p in parts),
           "variance_kept": 1 - rel, "variance_kept_census_sample": 1 - rel_s,
           "string_r2": string_r2(x, ids), "mean_abs_r_within": w, "mean_abs_r_between": b,
           **sharing(ids, co, cfg["n_folds"]), "seconds": seconds, "peak_rss_gb": peak_gb()}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, "x5_capq")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"])
    n, d = x.shape
    niter = cfg["pq"]["niter"]
    inputs = [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]]
    sample = np.sort(seeds.rng("slidewas_x4_census_sample", cohort=cfg["cohort"]).choice(n, 200_000, replace=False))
    sst_all, sst_sample = total_ss(x), total_ss(x, rows=sample)

    t0 = time.time()
    corr = correlation(x)
    print(f"correlation in {time.time() - t0:.0f} s", flush=True)
    np.save(out / "correlation.npy", corr)
    write_provenance(out / "correlation.npy", inputs, {"step": "X5"})
    halves = contiguous_parts(d, M)
    rows, partitions = [], {}

    def save(name, parts, codes, extra):
        partitions[name] = [p.tolist() for p in parts]
        np.save(out / f"codes_{name}.npy", codes)
        write_provenance(out / f"codes_{name}.npy", inputs, {"step": "X5", "code": name, "M": M, "nbits": NBITS, **extra})

    # pq: the stored X4.2 code
    x4 = step_dir(cfg, "x4_strings") / f"m{M}"
    codes, cents = np.load(x4 / "codes.npy"), list(np.load(x4 / "centroids.npy"))
    rows.append(measure("pq", x, halves, codes, cents, corr, co, cfg, sample, sst_all, sst_sample, 0.0))
    partitions["pq"] = [p.tolist() for p in halves]

    # pq_seed2: the census seed of X4.1
    t0 = time.time()
    seed = seeds.seed("slidewas_x4_census_pq", cohort=cfg["cohort"], arm=f"m{M}b{NBITS}")
    codes, cents = faiss_pq(x, seed, niter)
    rows.append(measure("pq_seed2", x, halves, codes, cents, corr, co, cfg, sample, sst_all, sst_sample, time.time() - t0))
    save("pq_seed2", halves, codes, {"seed": seed})

    # CAPQ: tree cut, then leaf order in equal halves
    for how in ("tree", "leaf"):
        name = f"capq_{how}"
        t0 = time.time()
        parts = capq_parts(corr, M, how)
        seed = seeds.seed("slidewas_x5_capq", cohort=cfg["cohort"], arm=name)
        codes, cents = kmeans_parts(x, parts, seed % (2 ** 31), niter)
        rows.append(measure(name, x, parts, codes, cents, corr, co, cfg, sample, sst_all, sst_sample, time.time() - t0))
        save(name, parts, codes, {"seed": seed})

    # OPQ: rotation fitted on every tile (FAISS may sample inside its own k-means steps), then PQ as X4.2
    t0 = time.time()
    opq = faiss.OPQMatrix(d, M)
    opq.max_train_points = n
    opq.verbose = True
    opq.train(x)
    xr = opq.apply(x)
    rot = faiss.vector_to_array(opq.A).reshape(d, d)
    seed = seeds.seed("slidewas_x5_capq", cohort=cfg["cohort"], arm="opq")
    codes, cents = faiss_pq(xr, seed, niter)
    # The rotation is orthonormal, so errors and R^2 in the rotated space equal those in the original.
    rows.append(measure("opq", xr, halves, codes, cents, None, co, cfg, sample, total_ss(xr), total_ss(xr, rows=sample),
                        time.time() - t0))
    save("opq", halves, codes, {"seed": seed, "opq_niter": opq.niter, "orthonormality_error":
                                float(np.abs(rot @ rot.T - np.eye(d)).max())})
    np.save(out / "opq_rotation.npy", rot)
    write_provenance(out / "opq_rotation.npy", inputs, {"step": "X5"})
    del xr

    f = out / "summary.tsv"
    df = pd.DataFrame(rows)
    df.to_csv(f, sep="\t", index=False)
    write_provenance(f, inputs, {"step": "X5", "faiss": faiss.__version__, "threads": THREADS})
    (out / "partitions.json").write_text(json.dumps(partitions) + "\n")
    write_provenance(out / "partitions.json", inputs, {"step": "X5"})

    pq = df.set_index("code").variance_kept
    noise = abs(pq["pq"] - pq["pq_seed2"])
    verdict = {}
    for c in ("capq_tree", "capq_leaf", "opq"):
        gain = pq[c] - pq["pq"]
        shared = float(df.set_index("code").loc[c, "tiles_shared_ge20_patients"])
        verdict[c] = {"gain_variance_kept": gain, "seed_noise": noise, "tiles_shared_ge20": shared,
                      "earns_scan": bool(gain >= 0.02 and gain > 2 * noise and shared >= 0.95)}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    write_provenance(out / "verdict.json", inputs, {"step": "X5"})
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
