"""X20 (somatic mutations): every somatic gene with enough carriers, scanned on its own.

Labels: a gene is 1 if a patient has a non-silent call in it with an allowed MC3 `FILTER` in the primary tumour, 0 if
the patient has exome data and no such call (Aim 1's T6-T8 rule, `aim1.labels.rules.mutation_status`), missing
otherwise. A gene is scanned if at least 20 cases and 20 controls remain among the patients its sites can inform
(`x12_labels.tested_mask`, the PheWAS floor). Tumour mutation burden (non-silent calls, log10(1 + n)) is a continuous
label scanned alongside, to see how much of a gene's signal is burden.

For each gene (all on the 3-byte strings with >= 20 carriers among its tested patients):
  scan     the saddlepoint scan of the share sum (`x12_phewas.one_label`: the true scan and 20 label permutations
           within site, for calibration);
  no_hyper the same scan without the hypermutated patients (burden above Q3 + 3 IQR);
  rep      calls on the three training folds of each outer fold (Bonferroni 5 % over that fold's strings, share sum,
           saddlepoint), checked in the held-out fold by the saddlepoint one-sided p.

    $PY -m slidewas.steps.x20_mutations
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from aim1.labels import rules
from aim1.labels.build_labels import read_mc3
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import DATA, load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import site_ranks
from slidewas.steps.x12_labels import tested_mask
from slidewas.steps.x12_phewas import ALPHA, MIN_CARRIERS, N_NULL, one_label
from slidewas.words import string_shares

MC3 = DATA / "labels" / "mc3.v0.2.8.PUBLIC.maf.gz"
ALLOWED = ["PASS", "wga", "native_wga_mix", "nonpreferredpair"]     # Aim 1's `mc3_allowed_filters`
SILENT = ["Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA", "IGR", "Splice_Region"]
FLOOR = 20
N_FOLDS = 5
N_JOBS = 40
Row = namedtuple("Row", "label kind")


# ----------------------------------------------------------------------------------------------------- labels
def mutation_table(patients: pd.DataFrame, site: np.ndarray):
    """Gene x patient 0/1 over the cohort's patients (NaN without exome data), the burden, and the gene summary."""
    pid = patients.patient_id.to_numpy()
    maf = read_mc3(MC3, pid)
    prim = rules.primary_rows(maf, "Tumor_Sample_Barcode")
    prim = prim.assign(patient=prim.Tumor_Sample_Barcode.map(rules.tcga_patient))
    exome = sorted(set(prim.patient) & set(pid))
    ok = prim.FILTER.map(lambda f: rules.mc3_filter_allowed(f, ALLOWED)).astype(bool) & \
        ~prim.Variant_Classification.isin(SILENT)
    hit = prim[ok & prim.patient.isin(exome)]
    pos = pd.Series(np.arange(len(pid)), index=pid)
    burden = np.full(len(pid), np.nan)
    burden[pos[exome].to_numpy()] = 0
    n_calls = hit.groupby("patient").size()
    burden[pos[n_calls.index].to_numpy()] = n_calls.to_numpy()
    carriers = hit.groupby("Hugo_Symbol").patient.agg(lambda s: pos[s.unique()].to_numpy())
    carriers = carriers[carriers.map(len) >= FLOOR]
    in_exome = np.zeros(len(pid), dtype=bool)
    in_exome[pos[exome].to_numpy()] = True
    cols, rows = {}, []
    for gene, idx in carriers.items():
        y = np.where(in_exome, 0.0, np.nan)
        y[idx] = 1.0
        d = pd.DataFrame({"y": y})
        t = tested_mask("binary", d, site)
        cases, controls = int(y[t].sum()), int((1 - y[t]).sum())
        rows.append({"gene": gene, "carriers": int(len(idx)), "tested": int(t.sum()), "cases": cases,
                     "controls": controls, "floor_pass": min(cases, controls) >= FLOOR})
        cols[gene], cols[f"{gene}_tested"] = y, t
    genes = pd.DataFrame(rows)
    return cols, burden, genes, exome


# ----------------------------------------------------------------------------------------------------- scans
def scan_rows(H, site, rows, y):
    """Saddlepoint scan of the share sum of a binary label over `rows`: the strings with >= 20 carriers and z, p."""
    cols = np.flatnonzero((H[rows] > 0).sum(0) >= MIN_CARRIERS)
    X = H[np.ix_(rows, cols)]
    s = site[rows]
    res = spa.scan(X, "binary", s, X == 0, y=y[rows])
    return cols, res


def tested_rows(site, y, keep):
    sub = pd.DataFrame({"y": np.where(keep, y, np.nan)})
    return np.flatnonzero(tested_mask("binary", sub, site))


def per_gene(H, site, fold, y, tested, hyper, gene):
    """No-hypermutator scan and the replication in unseen folds for one gene."""
    out = {"gene": gene}
    with threadpool_limits(1):
        rows = np.flatnonzero(tested & ~hyper)
        if min(y[rows].sum(), (1 - y[rows]).sum()) >= FLOOR:
            cols, res = scan_rows(H, site, rows, y)
            out["nohyper"] = pd.DataFrame({"idx": cols, "z": res["z"], "p": res["p_two"]})
        recs, strs = [], []
        for k in range(N_FOLDS):
            train = np.isin(fold, [f for f in range(N_FOLDS) if f not in (k, (k + 1) % N_FOLDS)])
            tr = tested_rows(site, y, train)
            te = tested_rows(site, y, fold == k)
            rec = {"gene": gene, "fold": k, "patients_train": len(tr), "patients_test": len(te)}
            if min(y[tr].sum(), (1 - y[tr]).sum()) < 5 or len(te) < 3:
                recs.append({**rec, "strings": 0, "calls": 0})
                continue
            cols, res = scan_rows(H, site, tr, y)
            W = len(cols)
            hits = np.flatnonzero(res["p_two"] <= ALPHA / W)
            recs.append({**rec, "strings": W, "calls": int(len(hits))})
            if len(hits) == 0:
                continue
            ct = cols[hits]
            Xt = H[np.ix_(te, ct)]
            rt = spa.scan(Xt, "binary", site[te], Xt == 0, y=y[te])
            sgn = np.sign(res["z"][hits])
            same = np.sign(np.nan_to_num(rt["z"])) == sgn
            p1 = np.where(sgn > 0, rt["p_upper"], rt["p_lower"])
            strs.append(pd.DataFrame({"gene": gene, "fold": k, "idx": ct, "z": res["z"][hits], "test_z": rt["z"],
                                      "same_direction": same, "replicated": same & (p1 < ALPHA)}))
    out["folds"] = pd.DataFrame(recs)
    out["strings"] = pd.concat(strs, ignore_index=True) if strs else pd.DataFrame()
    return out


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    out = out_dir(cfg, "x20_mutations")
    for d in ("labels", "null_hist", "nohyper"):
        (out / d).mkdir()
    co = load_cohort({**cfg, "task": "T2"})
    pat = co.patients[["patient_id", "site", "outer_fold"]].reset_index(drop=True)
    site, fold = pat.site.to_numpy(), pat.outer_fold.to_numpy()

    cols, burden, genes, exome = mutation_table(pat, site)
    genes.to_csv(out / "genes.tsv", sep="\t", index=False)
    scanned = genes[genes.floor_pass].reset_index(drop=True)
    print(f"{len(exome)} patients with exome data; {len(genes)} genes with >= {FLOOR} carriers; "
          f"{len(scanned)} pass the floor", flush=True)
    labels = pd.concat([pat, pd.DataFrame({k: cols[k] for k in cols})], axis=1)

    # burden: log10(1 + non-silent calls); hypermutated = above Q3 + 3 IQR among patients with exome data
    b = burden[~np.isnan(burden)]
    q1, q3 = np.percentile(b, [25, 75])
    cut = q3 + 3 * (q3 - q1)
    hyper = np.nan_to_num(burden, nan=0) > cut
    pd.DataFrame({"patient_id": pat.patient_id, "nonsilent_calls": burden, "hypermutated": hyper}).to_csv(
        out / "burden.tsv", sep="\t", index=False)
    print(f"hypermutated: > {cut:.0f} non-silent calls, {int(hyper.sum())} patients", flush=True)

    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)

    # burden scan (continuous, share sum)
    t_rows = np.flatnonzero(~np.isnan(burden) & tested_mask("continuous", pd.DataFrame({"y": np.log10(1 + burden)}),
                                                            site))
    lb = np.log10(1 + burden)
    with threadpool_limits(1):
        tcols = np.flatnonzero((H[t_rows] > 0).sum(0) >= MIN_CARRIERS)
        Xb = H[np.ix_(t_rows, tcols)]
        sb = site[t_rows]
        rb = spa.scan(Xb, "continuous", sb, Xb == 0, r=spa.residuals("continuous", sb, y=lb[t_rows]))
    pd.DataFrame({"idx": tcols, "z": rb["z"], "p": rb["p_two"]}).to_parquet(out / "burden_scan.parquet", index=False)

    rows = [Row(g, "binary") for g in scanned.gene]
    res = Parallel(n_jobs=N_JOBS, verbose=3)(delayed(one_label)(H, site, labels, r, cfg["cohort"], out) for r in rows)
    pd.DataFrame([r[0] for r in res]).to_csv(out / "timing.tsv", sep="\t", index=False)
    pd.DataFrame([n for r in res for n in r[1]]).to_parquet(out / "null.parquet", index=False)

    sub = Parallel(n_jobs=N_JOBS, verbose=3)(
        delayed(per_gene)(H, site, fold, labels[g].to_numpy(), labels[f"{g}_tested"].to_numpy(), hyper, g)
        for g in scanned.gene)
    pd.concat([s["folds"] for s in sub], ignore_index=True).to_csv(out / "rep_folds.tsv", sep="\t", index=False)
    strs = [s["strings"] for s in sub if len(s["strings"])]
    pd.concat(strs, ignore_index=True).to_parquet(out / "rep_strings.parquet", index=False)
    for s in sub:
        if "nohyper" in s:
            s["nohyper"].to_parquet(out / "nohyper" / f"{s['gene']}.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)
    inputs = [MC3, src]
    for f in ("genes.tsv", "burden.tsv", "burden_scan.parquet", "timing.tsv", "null.parquet", "rep_folds.tsv",
              "rep_strings.parquet", "labels.parquet"):
        write_provenance(out / f, inputs, {"step": "X20 mutations", "allowed": ALLOWED, "silent": SILENT,
                                           "floor": FLOOR, "hyper_cut": float(cut), "n_null": N_NULL})
    print("done", flush=True)


if __name__ == "__main__":
    main()
