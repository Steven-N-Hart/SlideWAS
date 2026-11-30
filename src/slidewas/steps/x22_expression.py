"""The transcriptome-wide scan: every gene of the PanCanAtlas RNA-seq matrix as its own binary trait.

Labels: the batch-corrected PanCanAtlas matrix (EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv, 20,531
genes), one primary-tumour aliquot per patient (sample type 01), aliquots marked `Do_not_use` in PanCanAtlas's
merged_sample_quality_annotations.tsv left out. For each gene, over the patients with a value: the top third (value
at or above the 2/3 quantile) is 1, the bottom third (at or below the 1/3 quantile) is 0, the middle third is left
out. A gene is scanned if its two cuts differ and neither group holds more than MAX_GROUP of the patients (ties at a
cut, mostly genes that are zero in many tumours, enlarge a group), and if at least 20 cases and 20 controls remain
among the patients its sites can inform (`x12_labels.tested_mask`, the PheWAS floor).

For each scanned gene (3-byte strings with >= 20 carriers among its tested patients):
  scan   the saddlepoint scan of the share sum (the binary call rule), timed (process time, one thread);
  null   N_NULL scans with the label permuted within site: lambda, the smallest p, counts below 10^-3 ... 10^-12,
         every null p below SMALL_P (so that calls at the line, known only once all genes are scanned, can be
         counted), and a histogram of -log10 p;
  rep    calls on the three training folds of each outer fold (Bonferroni 5 % over that fold's strings), checked in
         the held-out fold by the saddlepoint one-sided p (as `x20_mutations`).

Outputs ($S/x22_expression): genes.tsv, labels.npz (y and tested, genes x patients), tables/{key}.parquet (one per
scanned gene: idx, carriers, z, p_two, spa_ok), timing.tsv, null.parquet, null_small_p.parquet, null_hist.npz,
rep_folds.tsv, rep_strings.parquet, run.json.

    $PY -m slidewas.steps.x22_expression
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import DATA, load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x12_labels import tested_mask
from slidewas.steps.x12_phewas import ALPHA, BINS, MIN_CARRIERS, N_NULL, columns, lam, permuted_index
from slidewas.steps.x20_mutations import FLOOR, N_FOLDS, scan_rows, tested_rows
from slidewas.words import string_shares

PANCAN = DATA / "labels" / "pancanatlas"
EXPR = PANCAN / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"
QUALITY = PANCAN / "merged_sample_quality_annotations.tsv"
MAX_GROUP = 0.35            # largest share of patients in the top or the bottom group (ties at the cut)
SMALL_P = 1e-6              # null p-values below this are kept one by one
TAILS = tuple(10.0 ** -k for k in range(3, 13))
N_NULL_GENE = N_NULL["binary"]
N_JOBS = 100
CHUNK = 2000
TMP = DATA / "tmp"


# ----------------------------------------------------------------------------------------------------- labels
def gene_key(gene_id: str) -> str:
    """'SYMBOL|ENTREZ' as a file name: SYMBOL_ENTREZ, '?' (no symbol) as NA."""
    sym, entrez = gene_id.split("|")
    sym = "NA" if sym == "?" else re.sub(r"[^A-Za-z0-9._-]", "-", sym)
    return f"{sym}_{entrez}"


def aliquots(patient_ids: np.ndarray, header: pd.Index, quality: pd.DataFrame) -> pd.DataFrame:
    """One primary-tumour RNA-seq aliquot per cohort patient, `Do_not_use` aliquots left out."""
    a = pd.Series(header, name="aliquot")
    a = a[(a.str[13:15] == "01") & a.str[:12].isin(set(patient_ids))]
    q = quality[quality.platform.astype(str).str.contains("RNASeqV2")]
    bad = set(q.aliquot_barcode[q.Do_not_use.astype(str) == "True"])
    out = pd.DataFrame({"aliquot": a.to_numpy(), "patient_id": a.str[:12].to_numpy()})
    out["do_not_use"] = out.aliquot.isin(bad)
    if out.patient_id.duplicated().any():
        raise ValueError("More than one primary-tumour aliquot for a patient: add a rule to pick one.")
    return out


def tertile_label(v: np.ndarray):
    """Top third 1, bottom third 0, the rest NaN, over the finite values; the cuts and the group shares."""
    ok = np.isfinite(v)
    n = int(ok.sum())
    y = np.full(len(v), np.nan)
    if n == 0:
        return y, np.nan, np.nan, 0.0, 0.0
    lo, hi = np.quantile(v[ok], [1 / 3, 2 / 3])
    y[ok & (v <= lo)] = 0.0
    y[ok & (v >= hi)] = 1.0
    if lo >= hi:
        y[:] = np.nan
    return y, float(lo), float(hi), float((y == 0).sum() / n), float((y == 1).sum() / n)


def read_expression(patients: pd.DataFrame):
    """Genes x cohort patients (NaN where a patient has no usable aliquot), and the aliquot table."""
    header = pd.read_csv(EXPR, sep="\t", nrows=0).columns
    quality = pd.read_csv(QUALITY, sep="\t", low_memory=False)
    al = aliquots(patients.patient_id.to_numpy(), header[1:], quality)
    use = al[~al.do_not_use]
    e = pd.read_csv(EXPR, sep="\t", usecols=["gene_id", *use.aliquot], index_col="gene_id",
                    na_values=["NA", "NaN", ""])
    e = e[use.aliquot]
    e.columns = use.patient_id.to_numpy()
    E = e.reindex(columns=patients.patient_id.to_numpy()).to_numpy(dtype=np.float64)
    return E, e.index.to_numpy(), al


def gene_labels(E: np.ndarray, gene_ids: np.ndarray, site: np.ndarray):
    """y (genes x patients; 1, 0, NaN), tested (genes x patients) and the gene table."""
    Y = np.full(E.shape, np.nan)
    T = np.zeros(E.shape, dtype=bool)
    rows = []
    for g, gid in enumerate(gene_ids):
        y, lo, hi, s0, s1 = tertile_label(E[g])
        rec = {"key": gene_key(gid), "gene_id": gid, "symbol": gid.split("|")[0], "entrez": gid.split("|")[1],
               "patients": int(np.isfinite(E[g]).sum()), "cut_low": lo, "cut_high": hi, "share_low": s0,
               "share_high": s1}
        rec["cuts_pass"] = bool(np.isfinite(lo) and lo < hi and max(s0, s1) <= MAX_GROUP)
        if rec["cuts_pass"]:
            t = tested_mask("binary", pd.DataFrame({"y": y}), site)
            Y[g], T[g] = y, t
            rec.update(tested=int(t.sum()), cases=int(y[t].sum()), controls=int((1 - y[t]).sum()))
        else:
            rec.update(tested=0, cases=0, controls=0)
        rec["floor_pass"] = rec["cuts_pass"] and min(rec["cases"], rec["controls"]) >= FLOOR
        rows.append(rec)
    genes = pd.DataFrame(rows)
    if genes.key.duplicated().any():
        raise ValueError("Two genes share a file name.")
    return Y, T, genes


# ----------------------------------------------------------------------------------------------------- one gene
def null_scans(X, base, s, y, key, cohort, n_null=N_NULL_GENE, stream="slidewas_x22_null"):
    """n_null scans with y permuted within site: one record each, the p below SMALL_P, and the -log10 p histogram."""
    recs, small, hist = [], [], np.zeros(len(BINS) - 1, dtype=np.int64)
    m = X.shape[1]
    for d in range(n_null):
        rng = seeds.rng(stream, cohort=cohort, arm=key, draw=d)
        r = spa.scan(X, "binary", s, base, y=y[permuted_index(s, rng)])
        p = r["p_two"]
        rec = {"key": key, "draw": d, "strings": m, "lambda": lam(p), "min_p": float(np.nanmin(p)),
               "calls_gene": int((p <= ALPHA / m).sum()), "spa_failed": int((~r["spa_ok"]).sum())}
        for t in TAILS:
            rec[f"p<{t:g}"] = int((p < t).sum())
        recs.append(rec)
        j = np.flatnonzero(p < SMALL_P)
        if len(j):
            small.append(pd.DataFrame({"key": key, "draw": d, "col": j, "z": r["z"][j], "p": p[j]}))
        hist += np.histogram(-np.log10(np.clip(p[np.isfinite(p)], 1e-30, 1)), BINS)[0]
    return recs, small, hist


def replicate(H, site, fold, y, key):
    """Calls on 3 training folds (Bonferroni 5 % within the gene), checked in the held-out fold (`x20_mutations`)."""
    recs, strs = [], []
    for k in range(N_FOLDS):
        train = np.isin(fold, [f for f in range(N_FOLDS) if f not in (k, (k + 1) % N_FOLDS)])
        tr = tested_rows(site, y, train)
        te = tested_rows(site, y, fold == k)
        rec = {"key": key, "fold": k, "patients_train": len(tr), "patients_test": len(te)}
        if min(np.nansum(y[tr]), np.nansum(1 - y[tr])) < 5 or len(te) < 3:
            recs.append({**rec, "strings": 0, "calls": 0})
            continue
        cols, res = scan_rows(H, site, tr, y)
        if not len(cols):                   # no string with enough carriers among the training patients
            recs.append({**rec, "strings": 0, "calls": 0})
            continue
        hits = np.flatnonzero(res["p_two"] <= ALPHA / len(cols))
        recs.append({**rec, "strings": len(cols), "calls": int(len(hits))})
        if not len(hits):
            continue
        ct = cols[hits]
        Xt = H[np.ix_(te, ct)]
        rt = spa.scan(Xt, "binary", site[te], Xt == 0, y=y[te])
        sgn = np.sign(res["z"][hits])
        same = np.sign(np.nan_to_num(rt["z"])) == sgn
        p1 = np.where(sgn > 0, rt["p_upper"], rt["p_lower"])
        strs.append(pd.DataFrame({"key": key, "fold": k, "idx": ct, "z": res["z"][hits], "test_z": rt["z"],
                                  "same_direction": same, "replicated": same & (p1 < ALPHA)}))
    return recs, strs


def one_gene(H, site, fold, y, tested, key, cohort, tables, n_null=N_NULL_GENE, stream="slidewas_x22_null"):
    rows = np.flatnonzero(tested)
    with threadpool_limits(1), np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t0, w0 = time.process_time(), time.time()
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        base = X == 0
        yy = y[rows]
        res = spa.scan(X, "binary", s, base, y=yy)
        cpu, wall = time.process_time() - t0, time.time() - w0
        pd.DataFrame({"idx": cols.astype(np.int32), "carriers": (X > 0).sum(0).astype(np.int32), "z": res["z"],
                      "p_two": res["p_two"], "spa_ok": res["spa_ok"]}).to_parquet(tables / f"{key}.parquet",
                                                                                  index=False)
        t1 = time.process_time()
        nulls, small, hist = null_scans(X, base, s, yy, key, cohort, n_null, stream)
        null_cpu = time.process_time() - t1
        t2 = time.process_time()
        folds, strs = replicate(H, site, fold, y, key)
        rep_cpu = time.process_time() - t2
    for d in small:
        d["idx"] = cols[d.pop("col").to_numpy()]
    timing = {"key": key, "patients": len(rows), "strings": len(cols), "cpu_s": cpu, "wall_s": wall,
              "null_cpu_s": null_cpu, "rep_cpu_s": rep_cpu, "spa_failed": int((~res["spa_ok"]).sum()),
              "lambda": lam(res["p_two"]), "min_p": float(np.nanmin(res["p_two"])),
              "calls_gene": int((res["p_two"] <= ALPHA / len(cols)).sum())}
    return timing, nulls, small, hist, folds, strs


# ----------------------------------------------------------------------------------------------------- all genes
def scan_genes(cfg, co, site, fold, Y, T, keys, scanned, out, n_null=N_NULL_GENE, stream="slidewas_x22_null",
               n_jobs=N_JOBS):
    """`one_gene` for the rows `scanned` of Y and T, in chunks; writes out/tables and out/parts and the gathered
    timing, null and replication files. Returns the gathered files, the null histogram and run information."""
    tables, parts = out / "tables", out / "parts"
    tables.mkdir()
    parts.mkdir()
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    t0 = time.process_time()
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    load_cpu = time.process_time() - t0
    tmp = tempfile.TemporaryDirectory(dir=TMP)          # the workers read the shares from one memory-mapped file
    np.save(Path(tmp.name) / "shares.npy", H)
    H = np.load(Path(tmp.name) / "shares.npy", mmap_mode="r")

    hist = np.zeros(len(BINS) - 1, dtype=np.int64)
    w_scan = time.time()
    with Parallel(n_jobs=n_jobs, verbose=0) as par:
        for c, start in enumerate(range(0, len(scanned), CHUNK)):
            idx = scanned[start:start + CHUNK]
            res = par(delayed(one_gene)(H, site, fold, Y[g], T[g], keys[g], cfg["cohort"], tables, n_null, stream)
                      for g in idx)
            pd.DataFrame([r[0] for r in res]).to_csv(parts / f"timing_{c:02d}.tsv", sep="\t", index=False)
            pd.DataFrame([n for r in res for n in r[1]]).to_parquet(parts / f"null_{c:02d}.parquet", index=False)
            sm = [d for r in res for d in r[2]]
            if sm:
                pd.concat(sm, ignore_index=True).to_parquet(parts / f"null_small_p_{c:02d}.parquet", index=False)
            pd.DataFrame([f for r in res for f in r[4]]).to_csv(parts / f"rep_folds_{c:02d}.tsv", sep="\t",
                                                                 index=False)
            st = [d for r in res for d in r[5]]
            if st:
                pd.concat(st, ignore_index=True).to_parquet(parts / f"rep_strings_{c:02d}.parquet", index=False)
            for r in res:
                hist += r[3]
            print(f"chunk {c}: genes {start + len(idx)}/{len(scanned)}, {time.time() - w_scan:.0f}s", flush=True)
    scan_wall = time.time() - w_scan
    shape = list(H.shape)
    del H
    tmp.cleanup()

    def gather(pattern, reader):
        fs = sorted(parts.glob(pattern))
        return pd.concat([reader(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

    tsv = lambda f: pd.read_csv(f, sep="\t")
    files = {"timing.tsv": gather("timing_*.tsv", tsv), "null.parquet": gather("null_[0-9]*.parquet", pd.read_parquet),
             "null_small_p.parquet": gather("null_small_p_*.parquet", pd.read_parquet),
             "rep_folds.tsv": gather("rep_folds_*.tsv", tsv),
             "rep_strings.parquet": gather("rep_strings_*.parquet", pd.read_parquet)}
    for name, df in files.items():
        if name.endswith(".tsv"):
            df.to_csv(out / name, sep="\t", index=False)
        else:
            df.to_parquet(out / name, index=False)
    info = {"load_cpu_s": load_cpu, "shares_shape": shape, "scan_wall_s": scan_wall, "src": src}
    return files, hist, info


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    out = out_dir(cfg, "x22_expression")
    w_start = time.time()
    co = load_cohort({**cfg, "task": "T2"})
    pat = co.patients[["patient_id", "site", "outer_fold"]].reset_index(drop=True)
    site, fold = pat.site.to_numpy(), pat.outer_fold.to_numpy()

    t0 = time.time()
    E, gene_ids, al = read_expression(pat)
    read_s = time.time() - t0
    Y, T, genes = gene_labels(E, gene_ids, site)
    al.to_csv(out / "aliquots.tsv", sep="\t", index=False)
    genes.to_csv(out / "genes.tsv", sep="\t", index=False)
    np.savez_compressed(out / "labels.npz", y=Y.astype(np.float32), tested=T, keys=genes.key.to_numpy(),
                        patient_id=pat.patient_id.to_numpy())
    scanned = genes.index[genes.floor_pass].to_numpy()
    print(f"{len(al)} cohort patients with a primary-tumour aliquot, {int(al.do_not_use.sum())} do-not-use; "
          f"{len(genes)} genes, {int(genes.cuts_pass.sum())} pass the cuts, {len(scanned)} pass the floor "
          f"(read {read_s:.0f}s)", flush=True)

    files, hist, info = scan_genes(cfg, co, site, fold, Y, T, genes.key.to_numpy(), scanned, out)
    load_cpu, shape, scan_wall, src = info["load_cpu_s"], info["shares_shape"], info["scan_wall_s"], info["src"]
    np.savez(out / "null_hist.npz", bins=BINS, spa_sum=hist)
    run = {"patients_with_aliquot": len(al), "do_not_use": int(al.do_not_use.sum()), "genes": len(genes),
           "genes_cuts_pass": int(genes.cuts_pass.sum()), "genes_scanned": len(scanned), "n_null": N_NULL_GENE,
           "n_jobs": N_JOBS, "read_expression_wall_s": read_s, "load_strings_and_shares_cpu_s": load_cpu,
           "shares_shape": shape, "scan_null_rep_wall_s": scan_wall, "total_wall_s": time.time() - w_start}
    inputs = [EXPR, QUALITY, src]
    extra = {"step": "transcriptome scan", "max_group": MAX_GROUP, "floor": FLOOR, "n_null": N_NULL_GENE,
             "small_p": SMALL_P}
    write_json(out / "run.json", run, inputs, extra)
    for f in ("aliquots.tsv", "genes.tsv", "labels.npz", "null_hist.npz", *files):
        write_provenance(out / f, [], {**extra, "inputs_hashed_in": "run.json.provenance.json"})
    print(run, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
