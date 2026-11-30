"""X16: the 4-byte TCGA refit per fold, the point of the TCGA frontier above 3 bytes that x18_reference compares with.

    $PY -m slidewas.steps.x16_reference [--step NAME] [--folds 0 1 ...]

Per outer fold k the 4-byte codebook is fitted on every tile of the four other folds, every tile is coded, and only
fold k's test tiles are scored (GigaPath and Virchow2), as in X8.4 and X14.2. Writes reference_m4.tsv.
--folds restricts the folds (smoke tests only; the result is then not a reference).
"""
import argparse
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.referee import effective_strings, tile_fold
from slidewas.steps.x5_capq import peak_gb
from slidewas.steps.x8_checks import refit_ids
from slidewas.steps.x14_reference import pooled_row, score_fold

THREADS, M, NBITS = 24, 4, 8
PURPOSE = "slidewas_x16_ref_m4"
ARM = "tcga_m4_refit"


def main(step: str = "x16_reference", folds=None, x_path=None, m: int = M, purpose: str = PURPOSE, arm: str = ARM,
         out_name: str = "reference_m4.tsv", step_tag: str = "X16.3"):
    """Per-fold refit and scoring. The defaults are the 4-byte TCGA refit; x18_reference passes its averaged embeddings
    and code size."""
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    ref_dir = step_dir(cfg, "x8_referees")
    out = out_dir(cfg, step)
    co = load_cohort(cfg)
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    tf = tile_fold(co.tile_patient, pf, lab)
    folds = list(range(nf)) if folds is None else list(folds)
    x_path = x_path or cfg["paths"]["embeddings"]
    x = np.load(x_path)
    t0 = time.time()
    per_fold = []
    for k in folds:
        outside = np.flatnonzero(pf[co.tile_patient] != k)
        seed = seeds.seed(purpose, cohort=cfg["cohort"], draw=k)
        ids = refit_ids(x, "pq", m, NBITS, outside, seed, cfg["pq"]["niter"])
        res = score_fold(ids, k, co, pf, lab, tf, nf, ref_dir)
        res["k"], res["eff"] = k, effective_strings(ids)
        per_fold.append(res)
        print("ref", arm, k, len(outside), round(time.time() - t0), f"{peak_gb():.1f} GB", flush=True)
    df = pd.DataFrame([pooled_row(arm, per_fold, pf, lab)])
    df.to_csv(out / out_name, sep="\t", index=False)
    write_provenance(out / out_name, [x_path], {"step": step_tag, "M": m, "nbits": NBITS, "folds": folds,
                                                "seed_purpose": purpose, "faiss": faiss.__version__})
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x16_reference")
    ap.add_argument("--folds", type=int, nargs="+")
    a = ap.parse_args()
    main(a.step, a.folds)
