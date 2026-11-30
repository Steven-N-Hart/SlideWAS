"""X12.2-X12.4: the saddlepoint scan of every scanned label, the null scans, and the 14 X10 runs.

For each label of X12.1 that passes the floor: its tested patients, the strings with >= 20 carriers among them, and
for each string z, the saddlepoint tails and the normal p of the share sum and of the rank sum (`slidewas.spa`). The
true scan is timed (process time, one thread). Then the label is permuted within site (survival: the (time, event)
pairs) N_NULL times and every string is scanned again; each null scan keeps its calls, lambda, tail counts and a
histogram of -log10 p. The 14 X10 runs are scanned on X11.1's patients and strings, for the check against its exact
p-values.

    $PY -m slidewas.steps.x12_phewas
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st
from threadpoolctl import threadpool_limits

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import site_ranks
from slidewas.stats import informative
from slidewas.words import string_shares

N_NULL = {"binary": 20, "continuous": 100, "survival": 100}
MIN_CARRIERS, ALPHA = 20, 0.05
BINS = np.round(np.arange(0, 30.05, 0.1), 1)          # -log10 p bins of the null histograms
N_JOBS = 16


def lam(p):
    p = np.clip(p[np.isfinite(p)], 1e-300, 1)
    return float(np.median(st.chi2.isf(p, 1)) / st.chi2.ppf(0.5, 1))


def label_inputs(labels: pd.DataFrame, row: pd.Series):
    """The tested patients of a label and its values on them."""
    rows = np.flatnonzero(labels[f"{row.label}_tested"].to_numpy())
    if row.kind == "survival":
        return rows, {"time": labels[f"{row.label}_time"].to_numpy()[rows],
                      "event": labels[f"{row.label}_event"].to_numpy()[rows]}
    return rows, {"y": labels[row.label].to_numpy()[rows]}


def columns(H, rows):
    return np.flatnonzero((H[rows] > 0).sum(0) >= MIN_CARRIERS)


def scan_both(X, R, base, kind, s, v):
    """The saddlepoint scan of the share sum (X) and the rank sum (R)."""
    if kind == "binary":
        return (spa.scan(X, kind, s, base, y=v["y"]), spa.scan(R, kind, s, base, y=v["y"]))
    r = spa.residuals(kind, s, **v)
    return spa.scan(X, kind, s, base, r=r), spa.scan(R, kind, s, base, r=r)


def calls(a, b, m):
    """Calls of both sums at Bonferroni alpha / m, with one sign."""
    return (a["p_two"] <= ALPHA / m) & (b["p_two"] <= ALPHA / m) & (np.sign(a["z"]) == np.sign(b["z"]))


def table(cols, X, a, b, m):
    out = {"idx": cols, "carriers": (X > 0).sum(0)}
    for name, res in (("sum", a), ("rank", b)):
        for k in ("z", "p_two", "p_upper", "p_lower", "p_norm", "spa_ok"):
            out[f"{k}_{name}"] = res[k]
    out["called_label"] = calls(a, b, m)
    return pd.DataFrame(out)


def permuted_index(s, rng):
    """A permutation of the patients within site."""
    idx = np.arange(len(s))
    for g in np.unique(s):
        m = np.flatnonzero(s == g)
        idx[m] = m[rng.permutation(len(m))]
    return idx


def one_label(H, site, labels, row, cohort, out):
    rows, v = label_inputs(labels, row)
    with threadpool_limits(1):
        t0, w0 = time.process_time(), time.time()
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        base = X == 0
        R = site_ranks(X, s)
        a, b = scan_both(X, R, base, row.kind, s, v)
        cpu, wall = time.process_time() - t0, time.time() - w0
        m = len(cols)
        tab = table(cols, X, a, b, m)
        tab.to_parquet(out / "labels" / f"{row.label}.parquet", index=False)
        nulls, hist = [], {k: np.zeros(len(BINS) - 1, dtype=np.int64)
                           for k in ("spa_sum", "spa_rank", "norm_sum", "norm_rank")}
        for d in range(N_NULL[row.kind]):
            rng = seeds.rng("slidewas_x12_null", cohort=cohort, arm=row.label, draw=d)
            idx = permuted_index(s, rng)
            vp = {k: x[idx] for k, x in v.items()}
            pa, pb = scan_both(X, R, base, row.kind, s, vp)
            rec = {"label": row.label, "kind": row.kind, "draw": d, "strings": m,
                   "calls_both": int(calls(pa, pb, m).sum())}
            for name, res in (("sum", pa), ("rank", pb)):
                for meth, p in (("spa", res["p_two"]), ("norm", res["p_norm"])):
                    rec[f"{meth}_{name}_lambda"] = lam(p)
                    rec[f"{meth}_{name}_any"] = int((p <= ALPHA / m).sum())
                    for t in (1e-3, 1e-4, 1e-5):
                        rec[f"{meth}_{name}_p<{t:g}"] = int((p < t).sum())
                    hist[f"{meth}_{name}"] += np.histogram(-np.log10(np.clip(p, 1e-30, 1)), BINS)[0]
            nulls.append(rec)
    np.savez(out / "null_hist" / f"{row.label}.npz", bins=BINS, **hist)
    timing = {"label": row.label, "kind": row.kind, "patients": len(rows), "strings": m, "cpu_s": cpu, "wall_s": wall,
              "spa_failed_sum": int((~a["spa_ok"]).sum()), "spa_failed_rank": int((~b["spa_ok"]).sum()),
              "lambda_sum": lam(a["p_two"]), "lambda_rank": lam(b["p_two"]), "calls_label": int(tab.called_label.sum())}
    return timing, nulls


def one_run(H, cfg, name, out):
    """An X10 run on X11.1's patients and strings (x9.tested; >= 20 carriers among them)."""
    from slidewas.steps import x9_permtest as x9
    from slidewas.steps.x10_tasks import cohort_for
    co = cohort_for(cfg, name)
    y, site = co.patients.y.to_numpy(), co.patients.site.to_numpy()
    rows = x9.tested(y, site, np.flatnonzero(co.labelled()))
    with threadpool_limits(1):
        t0 = time.process_time()
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        a, b = scan_both(X, site_ranks(X, s), X == 0, "binary", s, {"y": y[rows].astype(float)})
        cpu = time.process_time() - t0
    table(cols, X, a, b, len(cols)).to_parquet(out / "x10_runs" / f"{name}.parquet", index=False)
    return {"label": name, "kind": "binary", "patients": len(rows), "strings": len(cols), "cpu_s": cpu}


def main():
    cfg = load_config()
    out = out_dir(cfg, "x12_phewas")
    for d in ("labels", "null_hist", "x10_runs"):
        (out / d).mkdir()
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet")
    counts = pd.read_csv(lab_dir / "counts.tsv", sep="\t")
    scanned = counts[counts.floor_pass].reset_index(drop=True)

    t0 = time.process_time()
    co = load_cohort({**cfg, "task": "T2"})
    if not (co.patients.patient_id.to_numpy() == labels.patient_id.to_numpy()).all():
        raise ValueError("The label table and the cohort list the patients in another order.")
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, kept = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    load_cpu = time.process_time() - t0
    site = co.patients.site.to_numpy()

    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(one_label)(H, site, labels, r, cfg["cohort"], out)
                                             for r in scanned.itertuples())
    timing = pd.DataFrame([r[0] for r in res])
    nulls = pd.DataFrame([n for r in res for n in r[1]])
    from slidewas.steps.x10_tasks import names
    runs = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(one_run)(H, cfg, n, out) for n in names())
    inputs = [src, lab_dir / "labels.parquet", lab_dir / "counts.tsv"]
    for name, df in (("timing.tsv", timing), ("x10_runs_timing.tsv", pd.DataFrame(runs))):
        df.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, {"step": "X12.2-X12.4"})
    nulls.to_parquet(out / "null.parquet", index=False)
    write_provenance(out / "null.parquet", inputs, {"step": "X12.3 (c)", "n_null": N_NULL})
    write_json(out / "run.json", {"load_strings_and_shares_cpu_s": load_cpu, "shares_shape": list(H.shape),
                                  "labels": len(scanned), "n_jobs": N_JOBS}, inputs, {"step": "X12.2-X12.4"})
    pd.set_option("display.width", 200)
    print(timing.to_string(index=False))


if __name__ == "__main__":
    main()
