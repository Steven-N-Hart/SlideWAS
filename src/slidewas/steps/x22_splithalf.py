"""Pairs of genes on disjoint halves of the patients (the transcriptome-wide scan's comparability check).

`x22_summary`'s pairs.tsv correlates the string z of two genes scanned on the same patients. That correlation
follows the correlation of their labels even when no string carries signal (`x25_splithalf`), so here, as for the
43 traits of Fig. 3b,c, the two genes are scanned on disjoint halves of the patients. The halves and the
permutations are those of `x25_splithalf` (its named seeds, split d = 0 ... R-1), so they are the halves of Fig. 3b,c.

Pairs: the PAIRS random gene pairs of `x22_summary` and its matched pairs (a gene against the clinical trait it
encodes: ESR1 and ER, PGR and PR, ERBB2 and HER2, CDH1 and lobular). For each split and pair, as `x25_splithalf`:
  rho_split       Spearman, over the strings tested in both (>= MIN_CARRIERS_HALF carriers in the half), of z(a, A)
                  with z(b, B), and of z(a, B) with z(b, A), their mean; then the mean over the splits;
  perm_rho_split  the same with the labels permuted within site (both members by one permutation, so the pair keeps
                  its label correlation and loses any link to the tissue);
  perm_rho_same   with those permuted labels, on the same patients (the full cohort, the scan's floor).
  reliability     per gene: Spearman of z(gene, A) with z(gene, B), mean over the splits.

Check before anything is written: on the full cohort with the scan's floor, CHECK genes (seeded draw) get the
strings and the z of the scan (`x22_expression/tables`).

Outputs ($S/x22_splithalf): pairs.tsv, genes.tsv (reliability), summary.json.

    $PY -m slidewas.steps.x22_splithalf
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x12_phewas import permuted_index
from slidewas.steps.x22_summary import MATCHED
from slidewas.steps.x25_splithalf import (MIN_CARRIERS, MIN_CARRIERS_HALF, R, Z_TOL, association, cross_rho, halves,
                                          nanmean_sd, rho, sparse_shares, trait_z)
from slidewas.words import string_shares

STEP = "x22_splithalf"
N_JOBS = R                  # one split per worker
CHECK = 50                  # genes checked against the scan


def check_against_scan(Hs, Hs2, items, site, tables, names) -> dict:
    """On the full cohort with the scan's floor, each gene of `names` must get its table's strings and z."""
    everyone = np.ones(len(site), dtype=bool)
    worst = 0.0
    for name in names:
        kind, lab = items[name]
        z, _ = trait_z(Hs, Hs2, kind, lab, site, everyone, MIN_CARRIERS)
        t = pd.read_parquet(tables / f"{name}.parquet", columns=["idx", "z"])
        mine = np.flatnonzero(np.isfinite(z))
        if not np.array_equal(mine, t.idx.to_numpy()):
            raise ValueError(f"{name}: {len(mine)} strings with a z here, {len(t)} in the scan.")
        worst = max(worst, float(np.nanmax(np.abs(z[mine] - t.z.to_numpy()))))
    if worst > Z_TOL:
        raise ValueError(f"The z of the scan is not reproduced: largest difference {worst:.3g}.")
    return {"genes": len(names), "max_abs_dz": worst}


def label_rho(items, a, b) -> float:
    """Spearman of two labels over the patients labelled for both (as `x22_summary`'s pairs.tsv)."""
    ya, yb = items[a][1].y.to_numpy(), items[b][1].y.to_numpy()
    both = np.isfinite(ya) & np.isfinite(yb)
    return float(spearmanr(ya[both], yb[both])[0]) if both.sum() > 10 else np.nan


def one_split(Hs, Hs2, items, site, pairs, cohort: str, d: int) -> dict:
    """Split d of `x25_splithalf`: the cross-half correlation of every pair, with real and with permuted labels,
    the same-patient correlation with permuted labels, and each member's split-half reliability."""
    a_half = halves(site, seeds.rng("slidewas_x25_split", cohort=cohort, draw=d))
    perm = permuted_index(site, seeds.rng("slidewas_x25_perm", cohort=cohort, draw=d))
    everyone = np.ones(len(site), dtype=bool)
    rel = {}

    def z_halves(name, permuted):
        kind, lab = items[name]
        lab = lab.iloc[perm].reset_index(drop=True) if permuted else lab
        Z = np.stack([trait_z(Hs, Hs2, kind, lab, site, h, MIN_CARRIERS_HALF)[0] for h in (a_half, ~a_half)])
        if not permuted and name not in rel:
            rel[name] = rho(Z[0], Z[1])[0]
        return Z, lab

    out = {"split": [], "strings": [], "perm_split": [], "perm_same": []}
    for a, b in pairs:
        za, _ = z_halves(a, False)
        zb, _ = z_halves(b, False)
        r, n = cross_rho(za, zb)
        out["split"].append(r)
        out["strings"].append(n)
        pa, la = z_halves(a, True)
        pb, lb = z_halves(b, True)
        out["perm_split"].append(cross_rho(pa, pb)[0])
        fa = trait_z(Hs, Hs2, items[a][0], la, site, everyone, MIN_CARRIERS)[0]
        fb = trait_z(Hs, Hs2, items[b][0], lb, site, everyone, MIN_CARRIERS)[0]
        out["perm_same"].append(rho(fa, fb)[0])
    res = {k: np.array(v) for k, v in out.items()}
    res["reliability"] = rel
    return res


def main():
    t_start = time.time()
    cfg = load_config()
    d = step_dir(cfg, "x22_expression")
    sm = step_dir(cfg, "x22_summary")
    co = load_cohort({**cfg, "task": "T2"})
    site = co.patients.site.to_numpy()
    lab = np.load(d / "labels.npz", allow_pickle=True)
    if not np.array_equal(lab["patient_id"], co.patients.patient_id.to_numpy()):
        raise ValueError("labels.npz patients differ from the cohort's")
    row = {k: i for i, k in enumerate(lab["keys"])}
    genes = pd.read_csv(sm / "genes.tsv", sep="\t")
    rp = pd.read_csv(sm / "pairs.tsv", sep="\t")
    mt = pd.read_csv(sm / "matched.tsv", sep="\t")
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet")
    if not (labels.patient_id.to_numpy() == co.patients.patient_id.to_numpy()).all():
        raise ValueError("The label table and the cohort list the patients in another order.")

    sym2key = dict(zip(genes.symbol, genes.key))
    gene_items = set(rp.a) | set(rp.b) | {sym2key[g] for g in mt.gene}
    items = {k: ("binary", pd.DataFrame({"y": lab["y"][row[k]].astype(float)})) for k in sorted(gene_items)}
    for t in mt.trait:
        items[t] = ("binary", pd.DataFrame({"y": labels[t].to_numpy(dtype=float)}))
    pairs = [(a, b) for a, b in zip(rp.a, rp.b)] + [(sym2key[g], t) for g, t in zip(mt.gene, mt.trait)]

    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    Hs, Hs2 = sparse_shares(H)
    del H
    rng = seeds.rng("slidewas_x22_splithalf_check", cohort=cfg["cohort"], arm="genes", draw=0)
    check = check_against_scan(Hs, Hs2, items, site, d / "tables",
                               sorted(rng.choice(sorted(gene_items), CHECK, replace=False)))
    print("z of the scan reproduced:", check, flush=True)

    out = out_dir(cfg, STEP)
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(one_split)(Hs, Hs2, items, site, pairs, cfg["cohort"], s)
                                             for s in range(R))
    stack = {k: np.stack([r[k] for r in res]) for k in ("split", "strings", "perm_split", "perm_same")}
    split, split_sd = nanmean_sd(stack["split"])
    psplit, psplit_sd = nanmean_sd(stack["perm_split"])
    psame, psame_sd = nanmean_sd(stack["perm_same"])
    n_rand = len(rp)
    pt = pd.DataFrame({"a": [p[0] for p in pairs], "b": [p[1] for p in pairs],
                       "set": ["random"] * n_rand + ["matched"] * len(mt),
                       "rho_label": np.r_[rp.rho_label.to_numpy(), [label_rho(items, *p) for p in pairs[n_rand:]]],
                       "rho_z_same": np.r_[rp.rho_z.to_numpy(), mt.rho_z.to_numpy()],
                       "rho_split": split, "rho_split_sd": split_sd,
                       "strings_split": np.nanmean(stack["strings"], 0),
                       "perm_rho_same": psame, "perm_rho_same_sd": psame_sd,
                       "perm_rho_split": psplit, "perm_rho_split_sd": psplit_sd})
    names = sorted({k for r in res for k in r["reliability"]})
    relm = np.array([[r["reliability"].get(k, np.nan) for k in names] for r in res])
    rel, rel_sd = nanmean_sd(relm)
    gt = pd.DataFrame({"name": names, "reliability": rel, "reliability_sd": rel_sd})
    calls = dict(zip(genes.key, genes.calls))
    gt["calls"] = gt.name.map(calls)

    rnd = pt[pt.set == "random"]
    summary = {"splits": R, "pairs_random": n_rand, "pairs_matched": len(mt), "min_carriers_half": MIN_CARRIERS_HALF,
               "check_against_scan": check,
               "against_rho_label": {c: association(rnd.rho_label, rnd[c]) for c in
                                     ("rho_z_same", "rho_split", "perm_rho_same", "perm_rho_split")},
               "perm_rho_split": {"mean": float(rnd.perm_rho_split.mean()), "sd": float(rnd.perm_rho_split.std()),
                                  "max_abs": float(rnd.perm_rho_split.abs().max())},
               "rho_split_random": {"mean": float(rnd.rho_split.mean()), "sd": float(rnd.rho_split.std())},
               "matched": {f"{a}, {b}": {c: float(r[c]) for c in ("rho_label", "rho_z_same", "rho_split", "rho_split_sd",
                                                                   "perm_rho_same", "perm_rho_split")}
                           for a, b, (_, r) in zip(mt.gene, mt.trait, pt[pt.set == "matched"].iterrows())},
               "reliability": {"genes_with_call": {"median": float(gt.reliability[gt.calls > 0].median()),
                                                   "n": int((gt.calls > 0).sum())},
                               "genes_without_call": {"median": float(gt.reliability[gt.calls == 0].median()),
                                                      "n": int((gt.calls == 0).sum())}},
               "runtime_s": round(time.time() - t_start, 1)}
    inputs = [d / "labels.npz", sm / "pairs.tsv", sm / "matched.tsv", sm / "genes.tsv", src,
              step_dir(cfg, "x12_labels") / "labels.parquet"]
    extra = {"step": STEP, "splits": R, "min_carriers_half": MIN_CARRIERS_HALF, "halves": "x25_splithalf seeds"}
    pt.to_csv(out / "pairs.tsv", sep="\t", index=False, float_format="%.6g")
    gt.to_csv(out / "genes.tsv", sep="\t", index=False, float_format="%.6g")
    for f in ("pairs.tsv", "genes.tsv"):
        write_provenance(out / f, inputs, extra)
    write_json(out / "summary.json", summary, inputs, extra)
    print(json.dumps({k: v for k, v in summary.items() if k != "check_against_scan"}, indent=1))


if __name__ == "__main__":
    main()
