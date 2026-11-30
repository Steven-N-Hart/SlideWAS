"""X15.3: a second TCGA codebook. 3-byte PQ (8 bits per part) on all TCGA tiles, a new seed.

    $PY -m slidewas.steps.x15_seed2

Writes codes_tcga_seed2.npy (n_tiles x 3 uint8, packed order) with provenance in out_dir(cfg, "x15_seed2").
Same settings as X4 (niter from the config, every tile used). No phenotype enters the fit.
"""
import time

import faiss
import numpy as np

from aim1 import seeds
from slidewas.io import load_config, out_dir, write_provenance
from slidewas.transfer import code_tiles, fit_pq

NBITS = 8
M = 3
THREADS = 24


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, "x15_seed2")
    x = np.load(cfg["paths"]["embeddings"])
    seed = seeds.seed("slidewas_x15_seed2", cohort=cfg["cohort"])
    t0 = time.time()
    pq = fit_pq(x, M, NBITS, seed, cfg["pq"]["niter"])
    codes = code_tiles(pq, x)
    assert len(codes) == cfg["n_tiles"], (len(codes), cfg["n_tiles"])
    print(f"seed-2 PQ in {time.time() - t0:.0f} s", flush=True)
    f = out / "codes_tcga_seed2.npy"
    np.save(f, codes)
    write_provenance(f, [cfg["paths"]["embeddings"], cfg["paths"]["embeddings_provenance"]],
                     {"step": "X15.3", "M": M, "nbits": NBITS, "seed": seed, "faiss": faiss.__version__,
                      "threads": THREADS, "niter": cfg["pq"]["niter"]})


if __name__ == "__main__":
    main()
