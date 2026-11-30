"""The transcriptome-wide scan, timed under the conditions of the Fig. 1c projection.

`x22_expression` ran 100 workers on 56 physical cores, so each gene's process time carries the contention of the
machine. This step repeats only the true scan of every gene (the strings with >= 20 carriers among its tested
patients, then the share-sum saddlepoint; no null scans, no replication) with N_JOBS workers, as `x12_phewas` did
for the 43 traits behind Fig. 1c, and times each gene the same way (process time, one thread). The 43-trait timing
covered two scans per trait (share sum and rank sum); this one covers the share sum alone, the binary call rule.
Each gene's p-values are checked against `x22_expression/tables/{key}.parquet` (outside the timed part).

Outputs ($S/x22_timing): timing.tsv (key, patients, strings, cpu_s, wall_s, same_p), run.json.

    $PY -m slidewas.steps.x22_timing
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x12_phewas import MIN_CARRIERS, N_JOBS, columns
from slidewas.steps.x22_expression import TMP
from slidewas.words import string_shares


def time_gene(H, site, y, tested, key, tables):
    """The true scan of one gene, timed as `x22_expression.one_gene` times it; then the check against its table."""
    rows = np.flatnonzero(tested)
    with threadpool_limits(1), np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t0, w0 = time.process_time(), time.time()
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        res = spa.scan(X, "binary", site[rows], X == 0, y=y[rows])
        cpu, wall = time.process_time() - t0, time.time() - w0
    t = pd.read_parquet(tables / f"{key}.parquet", columns=["idx", "p_two"])
    same = bool(np.array_equal(t.idx.to_numpy(), cols) and np.array_equal(t.p_two.to_numpy(), res["p_two"],
                                                                         equal_nan=True))
    return {"key": key, "patients": len(rows), "strings": len(cols), "cpu_s": cpu, "wall_s": wall, "same_p": same}


def main():
    cfg = load_config()
    d = step_dir(cfg, "x22_expression")
    out = out_dir(cfg, "x22_timing")
    co = load_cohort({**cfg, "task": "T2"})
    site = co.patients.site.to_numpy()
    lab = np.load(d / "labels.npz", allow_pickle=True)
    genes = pd.read_csv(d / "genes.tsv", sep="\t")
    keys = lab["keys"]
    if not np.array_equal(lab["patient_id"], co.patients.patient_id.to_numpy()):
        raise ValueError("labels.npz patients differ from the cohort's")
    scanned = genes.index[genes.floor_pass].to_numpy()

    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    tmp = tempfile.TemporaryDirectory(dir=TMP)
    np.save(Path(tmp.name) / "shares.npy", H)
    H = np.load(Path(tmp.name) / "shares.npy", mmap_mode="r")

    w0 = time.time()
    res = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(time_gene)(H, site, lab["y"][g], lab["tested"][g], keys[g], d / "tables") for g in scanned)
    wall = time.time() - w0
    del H
    tmp.cleanup()
    tim = pd.DataFrame(res)
    tim.to_csv(out / "timing.tsv", sep="\t", index=False)
    run = {"genes": len(tim), "n_jobs": N_JOBS, "wall_s": wall, "cpu_hours": float(tim.cpu_s.sum() / 3600),
           "median_cpu_s_per_gene": float(tim.cpu_s.median()), "genes_same_p": int(tim.same_p.sum()),
           "cpu_count": os.cpu_count()}
    inputs = [d / "labels.npz", d / "genes.tsv", src]
    write_json(out / "run.json", run, inputs, {"step": "transcriptome scan, timed with the workers of x12_phewas"})
    write_provenance(out / "timing.tsv", inputs, {"step": "transcriptome scan, timed"})
    print(run, flush=True)
    if run["genes_same_p"] != len(tim):
        raise SystemExit(f"{len(tim) - run['genes_same_p']} genes differ from x22_expression")


if __name__ == "__main__":
    main()
