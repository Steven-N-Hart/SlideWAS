"""X2: SlideWAS on the label-free PQ codewords (16 parts x 256 = 4,096 labels). Also holds `analyze`, the scan of
a label vocabulary that later steps use.

The codebook never saw a phenotype, so the scan on the training patients is evidence
(no circularity, unlike the remapped words). For each outer fold:
  1. scan: ER ~ site + share against ER ~ site, likelihood ratio, FDR 5 %;
  2. null: 100 permutations of ER within site (counts against chance, lambda);
  3. replication of the FDR hits in the test fold (same direction, p < 0.05);
  4. site control: Kruskal-Wallis of each share over the training sites (does a codeword mark site?);
  5. association score of the hits; threshold chosen on inner validation, then read on the test fold.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.refs import raw_predictions
from slidewas.stats import auroc, bh_reject, bootstrap_auroc, logistic_scan_site, permute_within
from slidewas.steps.x1_bits import pq_features

CHI2_MEDIAN = st.chi2.ppf(0.5, 1)


def lam(p):
    p = np.clip(p[np.isfinite(p)], 1e-300, 1)
    return float(np.median(st.chi2.isf(p, 1)) / CHI2_MEDIAN)


def score(H, rows, scan, t):
    sel = scan[(scan.p < t) & scan.converged]
    return H[np.ix_(rows, sel.idx.to_numpy())] @ sel.slope.to_numpy() if len(sel) else np.zeros(len(rows))


def run_fold(cfg, co, H, k, arm="x2_codeword", per_part=256):
    sc = cfg["scan"]
    y_all = co.patients.y.to_numpy()
    site_all = co.patients.site.to_numpy()
    tr = np.flatnonzero(co.train_mask(k, cfg["n_folds"]))
    te = np.flatnonzero(co.test_mask(k))
    va = np.flatnonzero(co.val_mask(k, cfg["n_folds"]))
    y, site = y_all[tr].astype(int), site_all[tr]
    carriers = (H[tr] > 0).sum(0)
    idx = np.flatnonzero(carriers >= sc["min_carriers"])
    X = H[np.ix_(tr, idx)]
    fit = logistic_scan_site(X, y, site, sc["max_iter"], sc["tol"])
    pos, neg = X[y == 1].mean(0), X[y == 0].mean(0)
    scan = pd.DataFrame({"idx": idx, "part": idx // per_part, "codeword": idx % per_part, "carriers": carriers[idx],
                         "enrichment": pos / np.where(neg > 0, neg, np.nan), "slope": fit["slope"],
                         "slope_sd": fit["slope"] * X.std(0), "p": fit["p"], "converged": fit["converged"]})
    scan["fdr_pass"] = bh_reject(scan.p.to_numpy(), sc["fdr"])
    # site control on the training patients
    groups = [X[site == s] for s in np.unique(site) if (site == s).sum() >= 5]
    scan["p_site"] = [st.kruskal(*[g[:, j] for g in groups]).pvalue for j in range(X.shape[1])]
    scan["site_fdr_pass"] = bh_reject(scan.p_site.to_numpy(), sc["fdr"])
    # replication in the test fold
    Xt = H[np.ix_(te, idx)]
    rep = logistic_scan_site(Xt, y_all[te].astype(int), site_all[te], sc["max_iter"], sc["tol"])
    scan["test_slope"], scan["test_p"] = rep["slope"], rep["p"]
    scan["fold"] = k
    # null
    thresholds = cfg["score"]["p_thresholds"]
    null = []
    for d in range(sc["n_permutations"]):
        rng = seeds.rng(sc["perm_purpose"], cohort=cfg["cohort"], arm=arm, draw=d, seed_index=k)
        pp = logistic_scan_site(X, permute_within(y, site, rng), site, sc["max_iter"], sc["tol"])["p"]
        null.append({"fold": k, "perm": d, "lambda": lam(pp), "fdr": int(bh_reject(pp, sc["fdr"]).sum()),
                     **{f"p<{t:g}": int((pp < t).sum()) for t in thresholds}})
    # association score: inner-validation AUROC per threshold
    val = [{"fold": k, "p_threshold": t, "val_auroc": auroc(y_all[va], score(H, va, scan, t))} for t in thresholds]
    null_cols = ["fold", "perm", "lambda", "fdr", *[f"p<{t:g}" for t in thresholds]]   # X12.5: none if 0 permutations
    return scan, pd.DataFrame(null, columns=null_cols), pd.DataFrame(val)


def main():
    cfg = load_config()
    out = out_dir(cfg, "x2_codeword_swas")
    co = load_cohort(cfg)
    w1 = Path(cfg["paths"]["codebook_dir"])
    _, H = pq_features(np.load(w1 / "codes.npy"), np.load(w1 / "centroids.npy"), co)
    analyze(cfg, co, H, out, [w1 / "codes.npy"], arm="x2_codeword", per_part=256, step="X2")


def analyze(cfg, co, H, out, inputs, arm, per_part, step, refs_fn=None):
    """The scan, null, replication, site control and association score of a label vocabulary H.
    refs_fn(patient_ids) -> {name: (patients, seeds)}: the references of the score (X10); default: the raw A0
    predictions of cfg["task"] and, if present, the X1 histogram score."""
    res = Parallel(n_jobs=5, verbose=5)(delayed(run_fold)(cfg, co, H, k, arm, per_part) for k in range(cfg["n_folds"]))
    scan = pd.concat([r[0] for r in res], ignore_index=True)
    null = pd.concat([r[1] for r in res], ignore_index=True)
    val = pd.concat([r[2] for r in res], ignore_index=True)
    for name, df in (("scan", scan), ("null", null), ("val_grid", val)):
        f = out / f"{name}.parquet"
        df.to_parquet(f, index=False)
        write_provenance(f, inputs, {"step": f"{step} {name}"})

    y_all, thresholds = co.patients.y.to_numpy(), cfg["score"]["p_thresholds"]
    summary = {"folds": []}
    for k, g in scan.groupby("fold"):
        n = len(g)
        h = g[g.fdr_pass & g.converged]
        nk = null[null.fold == k]
        same = np.sign(h.slope) == np.sign(h.test_slope)
        summary["folds"].append({
            "fold": k, "n_scanned": n, "lambda_true": lam(g.p.to_numpy()), "lambda_perm_median": float(nk["lambda"].median()),
            "fdr_hits": int(g.fdr_pass.sum()), "fdr_hits_enriched_in_ERpos": int((h.slope > 0).sum()),
            "fdr_hits_depleted_in_ERpos": int((h.slope < 0).sum()),
            "perm_mean_fdr": float(nk.fdr.mean()), "perm_share_any_fdr": float((nk.fdr > 0).mean()),
            **{f"p<{t:g} true/perm/chance": [int((g.p < t).sum()), float(nk[f"p<{t:g}"].mean()), t * n] for t in (1e-3, 1e-2, 5e-2)},
            "rep_same_direction": float(same.mean()) if len(h) else None,
            "rep_p05_same_direction": float((same & (h.test_p < 0.05)).mean()) if len(h) else None,
            "rep_spearman_effects": float(h.slope_sd.corr(h.test_slope, method="spearman")) if len(h) > 2 else None,
            "site_fdr_codewords": int(g.site_fdr_pass.sum()),
            "ER_hits_that_also_mark_site": int((h.site_fdr_pass).sum()),
        })
    # pooled replication over the five test folds
    h = scan[scan.fdr_pass & scan.converged]
    same = np.sign(h.slope) == np.sign(h.test_slope)
    n_same = int(same.sum())
    summary["pooled_replication"] = {
        "n_hits": len(h), "share_same_direction": n_same / len(h) if len(h) else None,
        "binomial_p_vs_half": float(st.binomtest(n_same, len(h), 0.5, alternative="greater").pvalue) if len(h) else None,
        "share_p05_same_direction": float((same & (h.test_p < 0.05)).mean()) if len(h) else None}
    # the same codeword over the folds
    folds_hit = scan[scan.fdr_pass & scan.converged].groupby("idx").fold.nunique()
    summary["codewords_hit_in_k_folds"] = {int(k): int(v) for k, v in folds_hit.value_counts().sort_index().items()}
    # association score: choose the threshold on inner validation, then read the test folds
    mv = val.groupby("p_threshold").val_auroc.mean()
    t_star = float(mv.idxmax())
    parts = []
    for k in range(cfg["n_folds"]):
        te = np.flatnonzero(co.test_mask(k))
        parts.append(pd.DataFrame({"patient_id": co.patients.patient_id.to_numpy()[te], "fold": k,
                                   "y": y_all[te].astype(int), "score": score(H, te, scan[scan.fold == k], t_star)}))
    sc = pd.concat(parts, ignore_index=True).set_index("patient_id")
    sc.to_csv(out / "scores.tsv", sep="\t")
    write_provenance(out / "scores.tsv", [out / "scan.parquet"], {"step": step, "p_threshold": t_star})
    if refs_fn is not None:
        refs = refs_fn(sc.index)
    else:
        refs = {agg: raw_predictions(cfg, agg)[0].loc[sc.index].drop(columns="y").to_numpy() for agg in ("abmil", "mean")}
        x1 = Path(cfg["paths"]["S"]) / "x1_bits"
        if (x1 / "scores_pq_hist.tsv").is_file():
            refs["pq_hist_lr"] = pd.read_csv(x1 / "scores_pq_hist.tsv", sep="\t").set_index("patient_id").loc[sc.index, ["score"]].to_numpy()
    rng = seeds.rng(cfg["bootstrap"]["purpose"], cohort=cfg["cohort"], arm=arm)
    summary["association_score"] = {"p_threshold": t_star, "mean_val_auroc": float(mv.max()),
                                    "val_by_threshold": {str(k): float(v) for k, v in mv.items()},
                                    "per_fold_auroc": [auroc(g.y, g.score) for _, g in sc.groupby("fold")],
                                    **bootstrap_auroc(sc.y.to_numpy(), sc.score.to_numpy(), refs, cfg["bootstrap"]["n"], rng)}
    # the most consistent hits: hit in the most folds, then smallest median p
    top = (scan[scan.fdr_pass & scan.converged].groupby(["idx", "part", "codeword"])
           .agg(folds_hit=("fold", "nunique"), median_p=("p", "median"), enrichment=("enrichment", "median"),
                slope_sd=("slope_sd", "median"), rep_same=("test_slope", lambda s: None),
                marks_site=("site_fdr_pass", "mean")).reset_index().drop(columns="rep_same")
           .sort_values(["folds_hit", "median_p"], ascending=[False, True]))
    top.to_csv(out / "top_hits.tsv", sep="\t", index=False)
    write_provenance(out / "top_hits.tsv", [out / "scan.parquet"], {"step": step})
    write_json(out / "summary.json", summary, [out / "scan.parquet", out / "null.parquet"], {"step": step})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary["folds"]).to_string(index=False))
    for k in ("pooled_replication", "codewords_hit_in_k_folds"):
        print(k, summary[k])
    a = summary["association_score"]
    print("association score", {k: a[k] for k in ("p_threshold", "mean_val_auroc", "auroc", "ci95", "diff_mean", "diff_mean_ci95")},
          {k: a[k] for k in a if k.startswith("diff_pq_hist")})
    print(top.head(15).round(4).to_string(index=False))
    return summary, top


if __name__ == "__main__":
    main()
