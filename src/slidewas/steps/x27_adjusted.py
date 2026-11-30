"""X27: the transcriptome-wide scan with each gene's label adjusted for proliferation, tumour purity and leukocytes.

Asks whether the gene associations of `x22_expression` follow how proliferative a tumour is and how much tumour the
sample holds, or the gene itself. Covariates, per patient:
  proliferation  the mean z, over the cohort patients with RNA-seq, of log2(1 + x) of the 11 PAM50 proliferation
                 genes (BIRC5, CCNB1, CDC20, NUF2, CEP55, NDC80, MKI67, PTTG1, RRM2, TYMS, UBE2C);
  purity         ABSOLUTE purity of the primary tumour (PanCanAtlas TCGA_mastercalls.abs_tables_JSedit.fixed.txt);
  leukocytes     the leukocyte fraction of the T10 task (Thorsson et al.).
For each gene, log2(1 + max(x, 0)) is regressed on site indicators and the three covariates over the patients with
all of them, and the residual takes the place of expression in `x22_expression.gene_labels` (top third against
bottom third, the same cuts, floor and saddlepoint scan), on the genes x22 scanned. The 11 genes of the index are
left out. Null scans use N_NULL_ADJ permutations within site per gene; replication in unseen folds is as in x22.

    $PY -m slidewas.steps.x27_adjusted run        # $S/x27_adjusted (as x22_expression, plus covariates.tsv)
    $PY -m slidewas.steps.x27_adjusted summary    # $S/x27_summary: before (x22) against after, by proliferation
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from slidewas.data import load_cohort
from slidewas.io import DATA, load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps import x22_expression as x22
from slidewas.steps.x12_phewas import BINS
from slidewas.steps.x20_summary import wilson
from slidewas.steps.x22_summary import counts_below, hist_counts_below, read_table

ABSOLUTE = DATA / "labels" / "pancanatlas_absolute" / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"
PROLIFERATION = ("BIRC5", "CCNB1", "CDC20", "NUF2", "CEP55", "NDC80", "MKI67", "PTTG1", "RRM2", "TYMS", "UBE2C")
COVARIATES = ("proliferation", "purity", "leukocytes")
N_NULL_ADJ = 2
N_JOBS_ADJ = 80                 # fewer workers than x22, leaving threads free for other jobs
STREAM = "slidewas_x27_null"
ALPHA = 0.05
RHO_BINS = (0.0, 0.2, 0.4, 0.6, 1.0)


# ----------------------------------------------------------------------------------------------------- covariates
def log_expression(E: np.ndarray) -> np.ndarray:
    return np.log2(1.0 + np.clip(E, 0.0, None))


def proliferation_index(L: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Mean over the PROLIFERATION genes of each gene's z over the patients with a value (NaN without RNA-seq)."""
    rows = np.flatnonzero(np.isin(symbols, PROLIFERATION))
    if len(rows) != len(PROLIFERATION):
        raise ValueError(f"Found {len(rows)} of the {len(PROLIFERATION)} proliferation genes.")
    sub = L[rows]
    z = (sub - np.nanmean(sub, axis=1, keepdims=True)) / np.nanstd(sub, axis=1, keepdims=True)
    return z.mean(axis=0)


def read_purity(patient_ids: np.ndarray) -> np.ndarray:
    """ABSOLUTE purity of each patient's primary tumour (sample type 01), NaN where there is none."""
    a = pd.read_csv(ABSOLUTE, sep="\t")
    a = a[a["array"].str.fullmatch(r"TCGA-..-....-01") & a.purity.notna()]
    a = a.assign(patient_id=a["array"].str[:12])
    if a.patient_id.duplicated().any():
        raise ValueError("More than one primary-tumour ABSOLUTE call for a patient.")
    return a.set_index("patient_id").purity.reindex(patient_ids).to_numpy(dtype=np.float64)


def residualize(L: np.ndarray, C: np.ndarray, site: np.ndarray) -> np.ndarray:
    """L (genes x patients) minus its least-squares fit on site indicators and the columns of C, over the patients
    with every covariate and a value; NaN elsewhere. Genes missing a patient of that set are fitted on their own."""
    ok = np.isfinite(C).all(axis=1)
    _, s = np.unique(site[ok], return_inverse=True)
    D = np.column_stack([np.eye(s.max() + 1)[s], C[ok]])
    R = np.full(L.shape, np.nan)
    sub = L[:, ok]
    full = np.isfinite(sub).all(axis=1)
    beta, *_ = np.linalg.lstsq(D, sub[full].T, rcond=None)
    R[np.ix_(np.flatnonzero(full), np.flatnonzero(ok))] = sub[full] - (D @ beta).T
    for g in np.flatnonzero(~full):
        m = np.isfinite(sub[g])
        if m.sum() > D.shape[1] + 2:
            b, *_ = np.linalg.lstsq(D[m], sub[g, m], rcond=None)
            cols = np.flatnonzero(ok)[m]
            R[g, cols] = sub[g, m] - D[m] @ b
    return R


def spearman_rows(L: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row of L with v over the patients where both are finite (rows with gaps NaN)."""
    m = np.isfinite(v) & np.isfinite(L).any(axis=0)
    rl = pd.DataFrame(L[:, m]).rank(axis=1).to_numpy()            # a gap gives a NaN rank, and the row NaN
    rv = pd.Series(v[m]).rank().to_numpy()
    rl = rl - rl.mean(axis=1, keepdims=True)
    rv = rv - rv.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rl @ rv) / np.sqrt((rl ** 2).sum(axis=1) * (rv ** 2).sum())


# ----------------------------------------------------------------------------------------------------- run
def run():
    cfg = load_config()
    out = out_dir(cfg, "x27_adjusted")
    w_start = time.time()
    co = load_cohort({**cfg, "task": "T2"})
    pat = co.patients[["patient_id", "site", "outer_fold"]].reset_index(drop=True)
    site, fold = pat.site.to_numpy(), pat.outer_fold.to_numpy()

    t0 = time.time()
    E, gene_ids, al = x22.read_expression(pat)
    read_s = time.time() - t0
    L = log_expression(E)
    symbols = np.array([g.split("|")[0] for g in gene_ids])
    labels = pd.read_parquet(cfg["paths"]["labels"])[["patient_id", "leukocyte_fraction"]].set_index("patient_id")
    cov = pd.DataFrame({"patient_id": pat.patient_id, "site": site,
                        "proliferation": proliferation_index(L, symbols),
                        "purity": read_purity(pat.patient_id.to_numpy()),
                        "leukocytes": labels.leukocyte_fraction.reindex(pat.patient_id).to_numpy(dtype=float)})
    C = cov[list(COVARIATES)].to_numpy()
    cov["complete"] = np.isfinite(C).all(axis=1) & np.isfinite(L).any(axis=0)
    R = residualize(L, C, site)

    Y, T, genes = x22.gene_labels(R, gene_ids, site)
    before = pd.read_csv(step_dir(cfg, "x22_expression") / "genes.tsv", sep="\t")
    genes["in_index"] = np.isin(genes.symbol, PROLIFERATION)
    genes["scanned_before"] = genes.key.isin(before.key[before.floor_pass])
    genes["floor_pass"] &= ~genes.in_index & genes.scanned_before
    for c in COVARIATES:
        genes[f"rho_{c}"] = spearman_rows(L, cov[c].to_numpy())
    genes["rho_expression_residual"] = [spearmanr(L[g][np.isfinite(R[g])], R[g][np.isfinite(R[g])])[0]
                                        if np.isfinite(R[g]).sum() > 10 else np.nan for g in range(len(genes))]
    al.to_csv(out / "aliquots.tsv", sep="\t", index=False)
    cov.to_csv(out / "covariates.tsv", sep="\t", index=False)
    genes.to_csv(out / "genes.tsv", sep="\t", index=False)
    np.savez_compressed(out / "labels.npz", y=Y.astype(np.float32), tested=T, keys=genes.key.to_numpy(),
                        patient_id=pat.patient_id.to_numpy())
    scanned = genes.index[genes.floor_pass].to_numpy()
    print(f"{int(cov.complete.sum())} patients with RNA-seq and every covariate; {len(genes)} genes, "
          f"{int(genes.cuts_pass.sum())} pass the cuts, {len(scanned)} scanned (read {read_s:.0f}s)", flush=True)
    print(cov[list(COVARIATES)].corr(method="spearman").round(2).to_string(), flush=True)

    files, hist, info = x22.scan_genes(cfg, co, site, fold, Y, T, genes.key.to_numpy(), scanned, out,
                                       n_null=N_NULL_ADJ, stream=STREAM, n_jobs=N_JOBS_ADJ)
    np.savez(out / "null_hist.npz", bins=BINS, spa_sum=hist)
    runrec = {"patients_with_aliquot": len(al), "do_not_use": int(al.do_not_use.sum()),
              "patients_complete": int(cov.complete.sum()), "genes": len(genes),
              "genes_cuts_pass": int(genes.cuts_pass.sum()), "genes_scanned": len(scanned), "n_null": N_NULL_ADJ,
              "n_jobs": N_JOBS_ADJ, "read_expression_wall_s": read_s,
              "load_strings_and_shares_cpu_s": info["load_cpu_s"], "shares_shape": info["shares_shape"],
              "scan_null_rep_wall_s": info["scan_wall_s"], "total_wall_s": time.time() - w_start}
    inputs = [x22.EXPR, x22.QUALITY, ABSOLUTE, Path(cfg["paths"]["labels"]), info["src"],
              step_dir(cfg, "x22_expression") / "genes.tsv"]
    extra = {"step": "transcriptome scan adjusted for proliferation, purity and leukocytes",
             "covariates": list(COVARIATES), "proliferation_genes": list(PROLIFERATION), "n_null": N_NULL_ADJ,
             "stream": STREAM, "max_group": x22.MAX_GROUP, "floor": x22.FLOOR}
    write_json(out / "run.json", runrec, inputs, extra)
    for f in ("aliquots.tsv", "covariates.tsv", "genes.tsv", "labels.npz", "null_hist.npz", *files):
        write_provenance(out / f, [], {**extra, "inputs_hashed_in": "run.json.provenance.json"})
    print(runrec, flush=True)
    print("done", flush=True)


# ----------------------------------------------------------------------------------------------------- summary
def gene_calls(d: Path, genes: pd.DataFrame):
    """Every scanned gene's table, the Bonferroni line over all of them, and calls per gene at that line."""
    tabs = Parallel(n_jobs=32, prefer="threads")(delayed(read_table)(d, k, i) for i, k in enumerate(genes.key))
    allt = pd.concat(tabs, ignore_index=True)
    thr = ALPHA / len(allt)
    allt["called"] = allt.p_two <= thr
    g = allt.groupby("gi")
    per = pd.DataFrame({"strings": g.size(), "calls": g.called.sum(), "min_p": g.p_two.min(),
                        "calls_pos": allt[allt.called & (allt.z > 0)].groupby("gi").size()})
    per = per.reindex(np.arange(len(genes))).fillna({"calls": 0, "calls_pos": 0})
    per.index = genes.key.to_numpy()
    return allt, thr, per


def by_rho(tab: pd.DataFrame, col: str) -> pd.DataFrame:
    b = pd.cut(tab.rho_proliferation.abs(), RHO_BINS, include_lowest=True)
    t = tab.groupby(b, observed=False).agg(genes=("key", "size"), genes_with=(col, lambda c: int((c > 0).sum())),
                                           associations=(col, "sum"))
    t["associations"] = t.associations.astype(int)
    return t


def summary():
    cfg = load_config()
    d0, d1 = step_dir(cfg, "x22_expression"), step_dir(cfg, "x27_adjusted")
    out = out_dir(cfg, "x27_summary")
    g1 = pd.read_csv(d1 / "genes.tsv", sep="\t")
    rho = g1.set_index("key")[[f"rho_{c}" for c in COVARIATES] + ["rho_expression_residual", "in_index"]]
    s1 = g1.query("floor_pass").reset_index(drop=True)
    s0 = pd.read_csv(d0 / "genes.tsv", sep="\t").query("floor_pass").reset_index(drop=True)
    _, thr0, per0 = gene_calls(d0, s0)
    all1, thr1, per1 = gene_calls(d1, s1)

    tab = s0[["key", "symbol"]].set_index("key").join(rho)
    tab["calls_before"] = per0.calls.astype(int)
    tab["min_p_before"] = per0.min_p
    tab["calls_after"] = per1.calls.reindex(tab.index)
    tab["calls_pos_after"] = per1.calls_pos.reindex(tab.index)
    tab["min_p_after"] = per1.min_p.reindex(tab.index)
    tab["scanned_after"] = tab.index.isin(s1.key)
    rep = pd.read_parquet(d1 / "rep_strings.parquet")
    r = rep.groupby("key")
    tab["rep_calls_after"] = r.size().reindex(tab.index).fillna(0).astype(int)
    tab["rep_same_after"] = r.same_direction.sum().reindex(tab.index).fillna(0).astype(int)
    tab = tab.reset_index().sort_values(["min_p_after", "key"], kind="stable").reset_index(drop=True)
    tab.to_csv(out / "genes.tsv", sep="\t", index=False)

    both = tab[tab.scanned_after]
    bins = by_rho(both, "calls_before").join(by_rho(both, "calls_after"), lsuffix="_before", rsuffix="_after")
    bins.index = bins.index.astype(str)
    bins.to_csv(out / "by_proliferation.tsv", sep="\t")

    nulls = pd.read_parquet(d1 / "null.parquet")
    small = pd.read_parquet(d1 / "null_small_p.parquet")
    nh = np.load(d1 / "null_hist.npz")
    n_null_tests = int(nulls.strings.sum())
    edges = np.round(np.arange(0, 12.05, 0.1), 1)
    cal = pd.DataFrame({"neglog10_threshold": edges, "null_observed": hist_counts_below(nh["spa_sum"], nh["bins"]),
                        "null_expected": n_null_tests * 10.0 ** -edges,
                        "true_observed": counts_below(all1.p_two.to_numpy()),
                        "true_expected": len(all1) * 10.0 ** -edges})
    cal.to_csv(out / "calibration.tsv", sep="\t", index=False)
    called1 = tab[tab.calls_after > 0]
    lo, hi = wilson(int(called1.rep_same_after.sum()), int(called1.rep_calls_after.sum()))
    cov = pd.read_csv(d1 / "covariates.tsv", sep="\t")
    run_rec = json.loads((d1 / "run.json").read_text())
    summ = {"patients_complete": int(cov.complete.sum()),
            "covariate_spearman": cov[list(COVARIATES)].corr(method="spearman").round(3).to_dict(),
            "before": {"genes_scanned": len(s0), "tests": int(per0.strings.sum()), "threshold": thr0,
                       "genes_with_association": int((per0.calls > 0).sum()), "associations": int(per0.calls.sum())},
            "after": {"genes_scanned": len(s1), "tests": int(per1.strings.sum()), "threshold": thr1,
                      "genes_with_association": int((per1.calls > 0).sum()), "associations": int(per1.calls.sum()),
                      "associations_enriched": int(per1.calls_pos.sum()),
                      "strings_associated": int(all1[all1.called].idx.nunique()),
                      "median_tested": float(s1.tested.median())},
            "genes_with_association_both": int(((both.calls_before > 0) & (both.calls_after > 0)).sum()),
            "genes_with_association_after_only": int(((both.calls_before == 0) & (both.calls_after > 0)).sum()),
            "null": {"scans": len(nulls), "tests": n_null_tests, "calls_at_line": int((small.p <= thr1).sum()),
                     "expected_calls_at_line": float(n_null_tests * thr1),
                     "tails": {f"p<{t:g}": {"observed": int(nulls[f"p<{t:g}"].sum()), "expected": n_null_tests * t}
                               for t in (1e-6, 1e-7, 1e-8, 1e-9)}},
            "replication_genes_with_association": {"checked": int(called1.rep_calls_after.sum()),
                                                   "same_direction": int(called1.rep_same_after.sum()),
                                                   "ci": [lo, hi]},
            "scan_cpu_hours": float(pd.read_csv(d1 / "timing.tsv", sep="\t").cpu_s.sum() / 3600),
            "run_wall_hours": float(run_rec["scan_null_rep_wall_s"] / 3600)}
    inputs = [d0 / "genes.tsv", d1 / "genes.tsv", d1 / "covariates.tsv", d1 / "null.parquet",
              d1 / "null_small_p.parquet", d1 / "rep_strings.parquet", d1 / "run.json"]
    extra = {"step": "adjusted transcriptome scan summary"}
    for f in ("genes.tsv", "by_proliferation.tsv", "calibration.tsv"):
        write_provenance(out / f, inputs, extra)
    write_json(out / "summary.json", summ, inputs, extra)
    pd.set_option("display.width", 250)
    print(json.dumps(summ, indent=1, default=float))
    print(bins.to_string())
    print(tab.head(40)[["symbol", "calls_before", "calls_after", "rho_proliferation", "rho_purity",
                        "rho_leukocytes", "min_p_after"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
