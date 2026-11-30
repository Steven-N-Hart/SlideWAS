"""X20 (somatic mutations): the summary tables of the mutation scan.

Reads `x20_mutations` (and `x20_exact` if it has run). Writes `$S/x20_summary`:
  genes.tsv    one row per scanned gene: carriers, strings, calls at the mutation-only line and at the line over all
               43 traits plus the genes, lambda, null calls, burden correlation, calls kept without hypermutated
               patients, replication in unseen folds;
  summary.json the totals.

    $PY -m slidewas.steps.x20_summary
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x13_runs import SUMMARY

ALPHA = 0.05
X20_SUMMARY = "x20_summary_v2"     # v2 includes the exact check of x20_exact


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    cfg = load_config()
    d = step_dir(cfg, "x20_mutations")
    out = out_dir(cfg, X20_SUMMARY)
    genes = pd.read_csv(d / "genes.tsv", sep="\t").query("floor_pass").reset_index(drop=True)
    tim = pd.read_csv(d / "timing.tsv", sep="\t").set_index("label")
    nulls = pd.read_parquet(d / "null.parquet")
    folds = pd.read_csv(d / "rep_folds.tsv", sep="\t")
    rep = pd.read_parquet(d / "rep_strings.parquet")
    burden = pd.read_parquet(d / "burden_scan.parquet").set_index("idx")
    m43 = json.loads((step_dir(cfg, SUMMARY) / "summary.json").read_text())["M"]

    tabs = {g: pd.read_parquet(d / "labels" / f"{g}.parquet") for g in genes.gene}
    M = int(sum(len(t) for t in tabs.values()))
    thr, thr_joint = ALPHA / M, ALPHA / (M + m43)
    rows = []
    for g in genes.gene:
        t = tabs[g].set_index("idx")
        called = t.p_two_sum <= thr
        joint = t.p_two_sum <= thr_joint
        b = burden.z.reindex(t.index)
        ok = b.notna() & t.z_sum.notna()
        rho = float(spearmanr(t.z_sum[ok], b[ok])[0]) if ok.sum() > 10 else np.nan
        nh = pd.read_parquet(d / "nohyper" / f"{g}.parquet").set_index("idx") \
            if (d / "nohyper" / f"{g}.parquet").is_file() else None
        kept = np.nan
        if nh is not None and called.any():
            c = t[called]
            n2 = nh.reindex(c.index)
            kept = int(((n2.p <= thr) & (np.sign(n2.z) == np.sign(c.z_sum))).sum())
        nl = nulls[nulls.label == g]
        r = rep[rep.gene == g]
        rf = folds[folds.gene == g]
        rows.append({"gene": g, "carriers": int(genes.set_index("gene").carriers[g]), "strings": len(t),
                     "calls": int(called.sum()), "calls_pos": int((called & (t.z_sum > 0)).sum()),
                     "calls_neg": int((called & (t.z_sum < 0)).sum()), "calls_joint_line": int(joint.sum()),
                     "min_p": float(t.p_two_sum.min()), "lambda": float(tim.lambda_sum[g]),
                     "null_scans": len(nl), "null_scans_with_call": int((nl.spa_sum_any > 0).sum()),
                     "burden_rho": rho, "calls_kept_without_hypermutated": kept,
                     "rep_calls": len(r), "rep_same": int(r.same_direction.sum()) if len(r) else 0,
                     "rep_replicated_p05": int(r.replicated.sum()) if len(r) else 0,
                     "rep_strings_tested": int(rf.strings.sum())})
    tab = pd.DataFrame(rows).sort_values(["min_p", "gene"]).reset_index(drop=True)
    lo_hi = [wilson(k, n) for k, n in zip(tab.rep_same, tab.rep_calls)]
    tab["rep_same_share"] = np.where(tab.rep_calls > 0, tab.rep_same / tab.rep_calls.clip(lower=1), np.nan)
    tab["rep_ci_lo"], tab["rep_ci_hi"] = [x[0] for x in lo_hi], [x[1] for x in lo_hi]
    tab.to_csv(out / "genes.tsv", sep="\t", index=False)

    called = tab[tab.calls > 0]
    summ = {"genes_scanned": len(tab), "strings_tested_total": M, "threshold": thr, "threshold_with_43_traits": thr_joint,
            "M_43_traits": m43, "genes_with_call": int(len(called)), "calls_total": int(tab.calls.sum()),
            "genes_with_call_joint_line": int((tab.calls_joint_line > 0).sum()),
            "calls_joint_line_total": int(tab.calls_joint_line.sum()),
            "null_scans": int(tab.null_scans.sum()), "null_scans_with_call": int(tab.null_scans_with_call.sum()),
            "median_lambda": float(tab["lambda"].median()), "max_lambda": float(tab["lambda"].max()),
            "calls_kept_without_hypermutated": int(called.calls_kept_without_hypermutated.sum()),
            "genes_with_call_burden_rho_gt_0.5": int((called.burden_rho.abs() > 0.5).sum()),
            "replication": {"calls_checked": int(tab.rep_calls.sum()), "same_direction": int(tab.rep_same.sum()),
                            "replicated_p05": int(tab.rep_replicated_p05.sum())}}
    ex = step_dir(cfg, "x20_exact") / "exact.parquet" if False else None
    exact_path = out.parent / "x20_exact" / "exact.parquet"
    if exact_path.is_file():
        e = pd.read_parquet(exact_path)
        B = 10_000_000
        up = e.z_spa >= 0
        cnt = np.where(up, e["ge"], e["le"])
        pe = np.minimum(1, 2 * (1 + cnt) / (B + 1))
        meas = cnt >= 100
        ee = np.log10(e.p_spa[meas] / pe[meas])
        summ["exact_check"] = {"strings": int(len(e)), "measured": int(meas.sum()),
                               "median_abs_e": float(ee.abs().median()), "p95_abs_e": float(ee.abs().quantile(0.95)),
                               "share_too_small_1.5x": float((ee < -np.log10(1.5)).mean()),
                               "min_e": float(ee.min()), "max_e": float(ee.max())}
        e.assign(p_exact=pe, measured=meas).to_parquet(out / "exact_compare.parquet", index=False)
    inputs = [d / "genes.tsv", d / "timing.tsv", d / "null.parquet", d / "rep_folds.tsv", d / "rep_strings.parquet"]
    write_provenance(out / "genes.tsv", inputs, {"step": "X20 summary"})
    write_json(out / "summary.json", summ, inputs, {"step": "X20 summary"})
    pd.set_option("display.width", 250)
    print(json.dumps(summ, indent=1))
    print(tab.head(30).drop(columns=["rep_ci_lo", "rep_ci_hi"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
