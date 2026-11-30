"""The null scans of `x12_phewas` again, with the calls of each call rule under both methods.

`x12_phewas` kept, for each null scan, the saddlepoint calls of both sums together but the normal-approximation calls
of each sum alone, so the two methods could not be set side by side under one rule. This step replays the same
1,280 null scans (same patients, strings, seeds and permutations) and counts, for the saddlepoint p and the normal p,
the Bonferroni calls (0.05 / strings of the label) of the share sum alone, the rank sum alone, and both sums with one
sign. The saddlepoint counts must equal those of `x12_phewas`; the step stops if they do not.

    $PY -m slidewas.steps.x12_null_rules
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import site_ranks
from slidewas.steps.x12_phewas import ALPHA, MIN_CARRIERS, N_NULL, columns, label_inputs, permuted_index, scan_both
from slidewas.words import string_shares

N_JOBS = 32
P = {"spa": "p_two", "norm": "p_norm"}


def rule_calls(a, b, m, p):
    """Calls of the share sum alone, the rank sum alone, and both sums with one sign, at Bonferroni 0.05 / m."""
    sa, sb = a[p] <= ALPHA / m, b[p] <= ALPHA / m
    return {"sum": int(sa.sum()), "rank": int(sb.sum()),
            "both": int((sa & sb & (np.sign(a["z"]) == np.sign(b["z"]))).sum())}


def one_label(H, site, labels, row, cohort):
    rows, v = label_inputs(labels, row)
    recs = []
    with threadpool_limits(1):
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        base = X == 0
        R = site_ranks(X, s)
        m = len(cols)
        for d in range(N_NULL[row.kind]):
            rng = seeds.rng("slidewas_x12_null", cohort=cohort, arm=row.label, draw=d)
            idx = permuted_index(s, rng)
            pa, pb = scan_both(X, R, base, row.kind, s, {k: x[idx] for k, x in v.items()})
            rec = {"label": row.label, "kind": row.kind, "draw": d, "strings": m}
            for meth, p in P.items():
                for rule, n in rule_calls(pa, pb, m, p).items():
                    rec[f"{meth}_{rule}"] = n
            recs.append(rec)
    return recs


def main():
    cfg = load_config()
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet")
    counts = pd.read_csv(lab_dir / "counts.tsv", sep="\t")
    scanned = counts[counts.floor_pass].reset_index(drop=True)
    old_path = step_dir(cfg, "x12_phewas") / "null.parquet"
    old = pd.read_parquet(old_path)

    co = load_cohort({**cfg, "task": "T2"})
    if not (co.patients.patient_id.to_numpy() == labels.patient_id.to_numpy()).all():
        raise ValueError("The label table and the cohort list the patients in another order.")
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()

    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(one_label)(H, site, labels, r, cfg["cohort"])
                                             for r in scanned.itertuples())
    null = pd.DataFrame([r for rs in res for r in rs])

    chk = null.merge(old[["label", "draw", "strings", "calls_both", "spa_sum_any", "spa_rank_any",
                          "norm_sum_any", "norm_rank_any"]], on=["label", "draw"], suffixes=("", "_x12"))
    pairs = [("strings", "strings_x12"), ("spa_both", "calls_both"), ("spa_sum", "spa_sum_any"),
             ("spa_rank", "spa_rank_any"), ("norm_sum", "norm_sum_any"), ("norm_rank", "norm_rank_any")]
    bad = {a: int((chk[a] != chk[b]).sum()) for a, b in pairs}
    if len(chk) != len(old) or any(bad.values()):
        raise ValueError(f"The replay does not reproduce x12_phewas: {len(chk)} of {len(old)} scans, mismatches {bad}")

    out = out_dir(cfg, "x12_null_rules")
    inputs = [src, lab_dir / "labels.parquet", lab_dir / "counts.tsv", old_path]
    null.to_parquet(out / "null.parquet", index=False)
    write_provenance(out / "null.parquet", inputs, {"n_null": N_NULL, "replay_of": "x12_phewas/null.parquet"})

    rows = []
    for kind, g in null.groupby("kind"):
        for meth in P:
            for rule in ("sum", "rank", "both"):
                k = int((g[f"{meth}_{rule}"] > 0).sum())
                rows.append({"kind": kind, "method": meth, "rule": rule, "scans": len(g), "scans_any_call": k,
                             "share": k / len(g)})
    bars = pd.DataFrame(rows)
    bars.to_csv(out / "bars.tsv", sep="\t", index=False)
    write_provenance(out / "bars.tsv", [out / "null.parquet"])
    print(bars.to_string(index=False))


if __name__ == "__main__":
    main()
