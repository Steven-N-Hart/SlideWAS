"""The transcriptome-wide scan, summarized: the line, the calls, the null scans, replication, comparability, cost.

Reads `x22_expression`. The line is Bonferroni 5 % over every test of the genes (one test per string with >= 20
carriers among a gene's tested patients); a call is a share-sum saddlepoint p at or below it (the binary call rule).
Writes `$S/x22_summary`:
  genes.tsv        one row per scanned gene, the most significant first (smallest p, then name): strings, calls
                   (higher, lower), calls within the gene, lambda, null calls, replication in unseen folds;
  calibration.tsv  for thresholds 10^-0.0 ... 10^-12.0: tests below them in the null scans and in the true scan,
                   against the number expected if every null p were uniform;
  phewas_string.tsv the string with the most genes called, against every gene that tests it (z, p, called);
  pairs.tsv        PAIRS random pairs of genes: Spearman correlation of string z (strings tested in both) and of
                   the labels (patients labelled for both), and of expression (all patients with both values);
  matched.tsv      genes against the clinical trait they encode (string z correlation, calls in both);
  summary.json     the totals and the cost.

    $PY -m slidewas.steps.x22_summary
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from aim1 import seeds
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x20_summary import wilson

ALPHA = 0.05
PAIRS = 5000
EDGES = np.round(np.arange(0, 12.05, 0.1), 1)               # -log10 thresholds of calibration.tsv
MATCHED = (("ESR1", "ER_ihc"), ("PGR", "PR_ihc"), ("ERBB2", "HER2_ihc"), ("CDH1", "lobular_vs_ductal"))
SECONDS_PER_TRAIT_PROJECTED = 7.2                           # Fig. 1c: the saddlepoint scan of one trait (median)
ABMIL_GPU_H_PER_TRAIT = 0.53                                # Fig. 1c: 40 ABMIL fits of one trait


def read_table(d, key, gi):
    t = pd.read_parquet(d / "tables" / f"{key}.parquet", columns=["idx", "z", "p_two"])
    t["gi"] = np.int32(gi)
    return t


def counts_below(p: np.ndarray, edges=EDGES) -> np.ndarray:
    """The number of p at or below 10^-e for each e."""
    lp = -np.log10(np.clip(p[np.isfinite(p)], 1e-300, 1))
    return np.array([(lp >= e).sum() for e in edges], dtype=np.int64)


def hist_counts_below(hist: np.ndarray, bins: np.ndarray, edges=EDGES) -> np.ndarray:
    """The same from a histogram of -log10 p on `bins` (each edge must be a bin edge)."""
    tail = np.r_[np.cumsum(hist[::-1])[::-1], 0]
    pos = np.searchsorted(np.round(bins, 1), np.round(edges, 1))
    if not np.allclose(bins[pos], edges):
        raise ValueError("A calibration edge is not a histogram bin edge.")
    return tail[pos]


def main():
    cfg = load_config()
    d = step_dir(cfg, "x22_expression")
    out = out_dir(cfg, "x22_summary")
    genes = pd.read_csv(d / "genes.tsv", sep="\t").query("floor_pass").reset_index(drop=True)
    tim = pd.read_csv(d / "timing.tsv", sep="\t").set_index("key")
    run = json.loads((d / "run.json").read_text())
    nulls = pd.read_parquet(d / "null.parquet")
    small = pd.read_parquet(d / "null_small_p.parquet")
    folds = pd.read_csv(d / "rep_folds.tsv", sep="\t")
    rep = pd.read_parquet(d / "rep_strings.parquet")
    nh = np.load(d / "null_hist.npz")

    tabs = Parallel(n_jobs=32, prefer="threads")(delayed(read_table)(d, k, i) for i, k in enumerate(genes.key))
    allt = pd.concat(tabs, ignore_index=True)
    del tabs
    M = len(allt)
    thr = ALPHA / M
    allt["called"] = allt.p_two <= thr
    keys = genes.key.to_numpy()

    # ------------------------------------------------------------------------------------------- per gene
    g = allt.groupby("gi")
    per = pd.DataFrame({"strings": g.size(), "calls": g.called.sum(),
                        "calls_pos": allt[allt.called & (allt.z > 0)].groupby("gi").size(),
                        "calls_neg": allt[allt.called & (allt.z < 0)].groupby("gi").size(),
                        "min_p": g.p_two.min()}).reindex(np.arange(len(keys))).fillna({"calls_pos": 0, "calls_neg": 0})
    per.index = keys[per.index]
    nl = nulls.groupby("key")
    sm_line = small[small.p <= thr].groupby("key").size()
    r = rep.groupby("key")
    tab = genes.set_index("key")[["symbol", "entrez", "patients", "tested", "cases", "controls"]].join(per)
    tab = tab.join(tim[["cpu_s", "lambda", "calls_gene", "spa_failed"]])
    tab["null_scans"] = nl.size()
    tab["null_calls_line"] = sm_line.reindex(tab.index).fillna(0).astype(int)
    tab["null_calls_gene"] = nl.calls_gene.sum()
    tab["rep_calls"] = r.size().reindex(tab.index).fillna(0).astype(int)
    tab["rep_same"] = r.same_direction.sum().reindex(tab.index).fillna(0).astype(int)
    tab["rep_replicated_p05"] = r.replicated.sum().reindex(tab.index).fillna(0).astype(int)
    tab["rep_strings_tested"] = folds.groupby("key").strings.sum().reindex(tab.index).fillna(0).astype(int)
    tab["rep_same_share"] = np.where(tab.rep_calls > 0, tab.rep_same / tab.rep_calls.clip(lower=1), np.nan)
    ci = [wilson(k, n) for k, n in zip(tab.rep_same, tab.rep_calls)]
    tab["rep_ci_lo"], tab["rep_ci_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    for c in ("calls", "calls_pos", "calls_neg"):
        tab[c] = tab[c].astype(int)
    tab = tab.reset_index().sort_values(["min_p", "key"], kind="stable").reset_index(drop=True)
    tab.to_csv(out / "genes.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------------------------------- calibration
    n_null_tests = int(nulls.strings.sum())
    null_below = hist_counts_below(nh["spa_sum"], nh["bins"])
    true_below = counts_below(allt.p_two.to_numpy())
    cal = pd.DataFrame({"neglog10_threshold": EDGES, "null_observed": null_below,
                        "null_expected": n_null_tests * 10.0 ** -EDGES, "true_observed": true_below,
                        "true_expected": M * 10.0 ** -EDGES})
    cal.to_csv(out / "calibration.tsv", sep="\t", index=False)
    null_line = int((small.p <= thr).sum())
    tails = {f"p<{t:g}": {"observed": int(nulls[f"p<{t:g}"].sum()), "expected": n_null_tests * t}
             for t in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)}

    # ------------------------------------------------------------------------------------------- one string
    best = int(allt[allt.called].groupby("idx").gi.nunique().idxmax())
    ps = allt[allt.idx == best].assign(key=lambda t: keys[t.gi.to_numpy()]).merge(genes[["key", "symbol"]],
                                                                                    on="key").drop(columns="gi")
    ps = ps.assign(neglog10_p=-np.log10(ps.p_two)).sort_values(["p_two", "key"]).reset_index(drop=True)
    ps.to_csv(out / "phewas_string.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------------------------------- pairs of genes
    lab = np.load(d / "labels.npz", allow_pickle=True)
    row = {k: i for i, k in enumerate(lab["keys"])}
    Y = lab["y"]
    Zw = np.full((int(allt.idx.max()) + 1, len(keys)), np.nan, dtype=np.float32)
    Zw[allt.idx.to_numpy(), allt.gi.to_numpy()] = allt.z.to_numpy()
    rng = seeds.rng("slidewas_x22_pairs", cohort=cfg["cohort"], arm="pairs", draw=0)
    pick = set()
    while len(pick) < PAIRS:
        a, b = sorted(rng.choice(len(keys), 2, replace=False))
        pick.add((int(a), int(b)))
    from slidewas.data import load_cohort
    from slidewas.steps.x22_expression import read_expression
    co = load_cohort({**cfg, "task": "T2"})
    E, gene_ids, _ = read_expression(co.patients.reset_index(drop=True))
    from slidewas.steps.x22_expression import gene_key
    erow = {gene_key(x): i for i, x in enumerate(gene_ids)}
    prs = []
    for a, b in sorted(pick):
        ka, kb = keys[a], keys[b]
        za, zb = Zw[:, a], Zw[:, b]
        m = np.isfinite(za) & np.isfinite(zb)
        ya, yb = Y[row[ka]], Y[row[kb]]
        both = np.isfinite(ya) & np.isfinite(yb)
        ea, eb = E[erow[ka]], E[erow[kb]]
        ok = np.isfinite(ea) & np.isfinite(eb)
        prs.append({"a": ka, "b": kb, "strings": int(m.sum()), "rho_z": spearmanr(za[m], zb[m])[0],
                    "patients_labelled": int(both.sum()),
                    "rho_label": spearmanr(ya[both], yb[both])[0] if both.sum() > 10 else np.nan,
                    "rho_expression": spearmanr(ea[ok], eb[ok])[0]})
    pairs = pd.DataFrame(prs)
    pairs.to_csv(out / "pairs.tsv", sep="\t", index=False)
    okp = pairs.rho_label.notna() & pairs.rho_z.notna()

    # ------------------------------------------------------------------------------------------- matched traits
    ph = step_dir(cfg, "x12_phewas") / "labels"
    phew = json.loads((step_dir(cfg, "x13_summary_v3") / "summary.json").read_text())["threshold"]
    mt = []
    for sym, trait in MATCHED:
        k = genes.key[genes.symbol == sym]
        if not len(k) or not (ph / f"{trait}.parquet").is_file():
            continue
        k = k.iloc[0]
        c = pd.read_parquet(ph / f"{trait}.parquet")[["idx", "z_sum", "p_two_sum"]].merge(
            allt[allt.gi == int(np.flatnonzero(keys == k)[0])][["idx", "z", "p_two"]], on="idx")
        mt.append({"gene": sym, "trait": trait, "strings": len(c), "rho_z": spearmanr(c.z_sum, c.z)[0],
                   "calls_gene": int((c.p_two <= thr).sum()), "calls_trait": int((c.p_two_sum <= phew).sum()),
                   "calls_both_same_sign": int(((c.p_two <= thr) & (c.p_two_sum <= phew) &
                                                (np.sign(c.z) == np.sign(c.z_sum))).sum())})
    pd.DataFrame(mt).to_csv(out / "matched.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------------------------------- totals
    called = tab[tab.calls > 0]
    cpu_h = float(tab.cpu_s.sum() / 3600)
    summ = {"genes_in_matrix": int(run["genes"]), "genes_scanned": len(tab), "patients": int(run["patients_with_aliquot"]
            - run["do_not_use"]), "median_tested": float(tab.tested.median()), "tests": M, "threshold": thr,
            "genes_with_call": len(called), "calls_total": int(tab.calls.sum()),
            "calls_pos": int(tab.calls_pos.sum()), "calls_neg": int(tab.calls_neg.sum()),
            "strings_called_in_any_gene": int(allt[allt.called].idx.nunique()),
            "genes_with_call_within_gene": int((tab.calls_gene > 0).sum()),
            "median_lambda": float(tab["lambda"].median()), "spa_failed": int(tab.spa_failed.sum()),
            "null": {"scans": len(nulls), "tests": n_null_tests, "calls_at_line": null_line,
                     "expected_calls_at_line": float(n_null_tests * thr),
                     "scans_with_call_within_gene": int((nulls.calls_gene > 0).sum()),
                     "expected_scans_with_call_within_gene_at_most": float(len(nulls) * ALPHA),
                     "median_lambda": float(nulls["lambda"].median()), "tails": tails},
            "replication": {"calls_checked": int(tab.rep_calls.sum()), "same_direction": int(tab.rep_same.sum()),
                            "replicated_p05": int(tab.rep_replicated_p05.sum()),
                            "genes_with_line_call": {"calls_checked": int(called.rep_calls.sum()),
                                                     "same_direction": int(called.rep_same.sum())},
                            "genes_without_line_call": {
                                "calls_checked": int(tab[tab.calls == 0].rep_calls.sum()),
                                "same_direction": int(tab[tab.calls == 0].rep_same.sum())}},
            "phewas_string": {"idx": best, "genes_tested": len(ps), "genes_called": int(ps.called.sum()),
                              "genes_called_pos": int((ps.called & (ps.z > 0)).sum()),
                              "genes_called_neg": int((ps.called & (ps.z < 0)).sum())},
            "pairs": {"pairs": int(okp.sum()), "spearman_z_vs_label": float(spearmanr(pairs.rho_z[okp],
                                                                                     pairs.rho_label[okp])[0]),
                      "spearman_z_vs_expression": float(spearmanr(pairs.rho_z[okp], pairs.rho_expression[okp])[0])},
            "cost": {"scan_cpu_hours": cpu_h, "median_cpu_s_per_gene": float(tab.cpu_s.median()),
                     "projected_cpu_hours_at_7.2_s": len(tab) * SECONDS_PER_TRAIT_PROJECTED / 3600,
                     "abmil_projected_gpu_hours": len(tab) * ABMIL_GPU_H_PER_TRAIT,
                     "null_cpu_hours": float(tim.null_cpu_s.sum() / 3600),
                     "rep_cpu_hours": float(tim.rep_cpu_s.sum() / 3600),
                     "run_wall_hours": float(run["scan_null_rep_wall_s"] / 3600), "workers": int(run["n_jobs"]),
                     "load_strings_and_shares_cpu_s": float(run["load_strings_and_shares_cpu_s"])}}
    inputs = [d / f for f in ("genes.tsv", "timing.tsv", "null.parquet", "null_small_p.parquet", "rep_folds.tsv",
                              "rep_strings.parquet", "run.json", "null_hist.npz", "labels.npz")]
    for f in ("genes.tsv", "calibration.tsv", "phewas_string.tsv", "pairs.tsv", "matched.tsv"):
        write_provenance(out / f, inputs, {"step": "transcriptome scan summary"})
    write_json(out / "summary.json", summ, inputs, {"step": "transcriptome scan summary"})
    pd.set_option("display.width", 250)
    print(json.dumps(summ, indent=1, default=float))
    print(tab.head(30).drop(columns=["rep_ci_lo", "rep_ci_hi"]).round(3).to_string(index=False))
    print(pd.DataFrame(mt).to_string(index=False))


if __name__ == "__main__":
    main()
