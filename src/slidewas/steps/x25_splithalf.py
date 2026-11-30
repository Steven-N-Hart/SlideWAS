"""Cross-trait concordance on disjoint halves of the patients.

Two traits scanned on the same patients have correlated string z even when no string carries signal: when the labels
are permuted within site, the correlation over strings of the two share-sum z is the correlation of the two traits'
residuals. So the correlation of string z between two traits (`x12_summary`'s pairs.tsv; Fig. 3b,c) partly restates
the correlation of their labels. Here the two traits are scanned on disjoint halves of the patients, where that
correlation is 0 unless strings carry signal for both traits.

For each of R random splits, the patients of every tissue source site are divided at random into halves A and B
(sizes within one of each other in every site; one split for all traits). For each of the 43 traits of the scan
(`x13_runs`, each trait once) and each half: the half's labelled patients in the sites that can inform the label
within the half (`x12_labels.tested_mask`), the residual of the label given site recomputed on them (`slidewas.spa`),
and the share-sum z of every string with at least MIN_CARRIERS_HALF carriers among them: T over its exact sd under
permutation within site, the z of the scan (`spa.perm_z`, computed here on sparse shares).

  pair (a, b)   Spearman, over the strings tested in both, of z(a, half A) with z(b, half B), and of z(a, B) with
                z(b, A); their mean; then the mean over the splits (`rho_split`, with its SD over the splits).
  trait         Spearman of z(a, A) with z(a, B), mean over the splits: the split-half reliability of its z.
  control       in each split the patients' labels are permuted within site, all traits together, so the traits keep
                their correlations with each other and lose any link to the tissue. `perm_rho_same`: the correlation
                of string z on the same patients (the full cohort, the scan's floor of MIN_CARRIERS carriers);
                `perm_rho_split`: on the disjoint halves. Without signal the first follows the correlation of the
                labels and the second is 0.

Check before anything is written: on the full cohort with the scan's floor, every trait gets the strings and the z
of the scan (`x13_summary_v3/calls`).

    $PY -m slidewas.steps.x25_splithalf
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import pearsonr, rankdata, spearmanr

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x10_tasks import cohort_for
from slidewas.steps.x12_phewas import permuted_index
from slidewas.steps.x12_replication import residual, subset
from slidewas.steps.x13_runs import DUPLICATES, SUMMARY, TASKS, by_significance
from slidewas.words import string_shares

STEP = "x25_splithalf"
R = 20                                    # random splits
N_JOBS = 4                                # splits at a time
MIN_CARRIERS, MIN_CARRIERS_HALF = 20, 10  # the scan's floor; the floor within a half
MIN_STRINGS = 30                          # fewer strings tested in both: no correlation
Z_TOL = 1e-6                              # the check against the scan's z
NAMED = [("ER_ihc", "T5_Basal"), ("age", "postmenopausal"), ("ER_ihc", "PR_ihc"), ("T1", "T8")]


# ----------------------------------------------------------------------------------------------------- pieces
def halves(site: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """True for the patients of half A. The patients of each site are divided at random, the two sizes within one
    of each other; the odd patient of a site goes to either half with equal chance."""
    a = np.zeros(len(site), dtype=bool)
    for s in np.unique(site):
        m = rng.permutation(np.flatnonzero(site == s))
        a[m[:len(m) // 2 + (len(m) % 2) * int(rng.integers(2))]] = True
    return a


def sparse_shares(H: np.ndarray) -> tuple:
    """The shares and their squares as CSR matrices (the shares are zero for most patients)."""
    Hs = sp.csr_matrix(H)
    return Hs, Hs.multiply(Hs).tocsr()


def perm_z(X: sp.csr_matrix, X2: sp.csr_matrix, r: np.ndarray, site: np.ndarray) -> tuple:
    """`spa.perm_z` on sparse shares: T = r @ X and its exact sd when r is permuted within site,
    Var T = sum_s (sum r^2) (sum (x - xbar)^2) / (n_s - 1). Sites of one patient carry no weight."""
    sidx = spa.site_codes(site)
    n = len(sidx)
    G = sp.csr_matrix((np.ones(n), (sidx, np.arange(n))), shape=(int(sidx.max()) + 1, n))
    n_s = np.asarray(G.sum(1)).ravel()
    a = np.where(n_s > 1, (G @ (r ** 2)) / np.maximum(n_s - 1, 1), 0.0)
    Sx, Sx2 = (G @ X).toarray(), (G @ X2).toarray()
    var = a @ np.maximum(Sx2 - Sx ** 2 / n_s[:, None], 0.0)
    return np.asarray(X.T @ r).ravel(), np.sqrt(var)


def trait_z(Hs, Hs2, kind: str, lab: pd.DataFrame, site: np.ndarray, keep: np.ndarray, min_carriers: int) -> tuple:
    """The share-sum z of every string for one trait on the patients of `keep`: its labelled patients in the sites
    that can inform the label among them, the residual recomputed on them. NaN for a string with fewer than
    `min_carriers` carriers among them (or sd T = 0). Also the number of patients."""
    rows, v = subset(lab, kind, keep, site)
    z = np.full(Hs.shape[1], np.nan)
    if len(rows) < 2:
        return z, len(rows)
    s = site[rows]
    X = Hs[rows]
    T, sd = perm_z(X, Hs2[rows], residual(kind, s, v), s)
    ok = (X.getnnz(axis=0) >= min_carriers) & (sd > 0)
    z[ok] = T[ok] / sd[ok]
    return z, len(rows)


def ranks(v: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties averaged (`scipy.stats.rankdata`); one sort when no two values are equal."""
    order = np.argsort(v, kind="stable")
    s = v[order]
    if (s[1:] == s[:-1]).any():
        return rankdata(v)
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    return r


def rho(x: np.ndarray, y: np.ndarray, min_strings: int = MIN_STRINGS) -> tuple:
    """Spearman over the strings with a z in both (NaN: not tested), and their number. NaN with fewer than
    `min_strings` of them."""
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < min_strings:
        return np.nan, n
    a, b = ranks(x[m]), ranks(y[m])
    a -= a.mean()
    b -= b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return (float(a @ b / d) if d > 0 else np.nan), n


def cross_rho(za: np.ndarray, zb: np.ndarray, min_strings: int = MIN_STRINGS) -> tuple:
    """Two traits on disjoint halves. za, zb: (2, strings), the z of each trait in halves A and B. The mean of
    rho(a in A, b in B) and rho(a in B, b in A) (of the one that exists, if only one does), and the mean number
    of strings."""
    (r1, n1), (r2, n2) = rho(za[0], zb[1], min_strings), rho(za[1], zb[0], min_strings)
    both = [r for r in (r1, r2) if np.isfinite(r)]
    return (float(np.mean(both)) if both else np.nan), (n1 + n2) / 2


def association(x, y) -> dict:
    """Spearman, Pearson and the least-squares slope through the origin of y on x, over the pairs with both."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return {"pairs": int(len(x)), "spearman": None, "pearson": None, "slope_through_origin": None}
    return {"pairs": int(len(x)), "spearman": float(spearmanr(x, y)[0]), "pearson": float(pearsonr(x, y)[0]),
            "slope_through_origin": float((x @ y) / (x @ x))}


# ----------------------------------------------------------------------------------------------------- data
def load_runs(cfg, co, tab: pd.DataFrame) -> list:
    """(run, kind, label frame) for the runs of the scan: a prediction task's label from its cohort, a clinical
    field from the label table."""
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet")
    pid = co.patients.patient_id.to_numpy()
    if not (labels.patient_id.to_numpy() == pid).all():
        raise ValueError("The label table and the cohort list the patients in another order.")
    runs = []
    for r in tab.itertuples():
        if r.category == TASKS:
            c = cohort_for(cfg, r.run)
            if not (c.patients.patient_id.to_numpy() == pid).all():
                raise ValueError(f"{r.run}: the patients are in another order.")
            lab = pd.DataFrame({"y": c.patients.y.to_numpy(dtype=float)})
        elif r.kind == "survival":
            lab = pd.DataFrame({"time": labels[f"{r.run}_time"].to_numpy(), "event": labels[f"{r.run}_event"].to_numpy()})
        else:
            lab = pd.DataFrame({"y": labels[r.run].to_numpy(dtype=float)})
        runs.append((r.run, r.kind, lab))
    return runs


def check_against_scan(Hs, Hs2, runs, site, calls_dir) -> dict:
    """On the full cohort with the scan's floor, each trait must get the scan's strings and z."""
    everyone = np.ones(len(site), dtype=bool)
    worst, out = 0.0, {}
    for name, kind, lab in runs:
        z, n = trait_z(Hs, Hs2, kind, lab, site, everyone, MIN_CARRIERS)
        t = pd.read_parquet(calls_dir / f"{name}.parquet", columns=["idx", "z_sum"])
        mine = np.flatnonzero(np.isfinite(z))
        theirs = t.idx.to_numpy()[np.isfinite(t.z_sum.to_numpy())]
        if not np.array_equal(mine, np.sort(theirs)):
            raise ValueError(f"{name}: {len(mine)} strings with a z here, {len(theirs)} in the scan.")
        d = float(np.nanmax(np.abs(z[t.idx.to_numpy()] - t.z_sum.to_numpy())))
        out[name] = {"kind": kind, "patients": n, "strings": int(len(mine)), "max_abs_dz": d}
        worst = max(worst, d)
    if worst > Z_TOL:
        raise ValueError(f"The z of the scan is not reproduced: largest difference {worst:.3g}.")
    return {"max_abs_dz": worst, "by_kind": {k: max(v["max_abs_dz"] for v in out.values() if v["kind"] == k)
                                             for k in sorted({v["kind"] for v in out.values()})}, "runs": out}


# ----------------------------------------------------------------------------------------------------- one split
def one_split(Hs, Hs2, runs, site, pair_idx, a_half, perm) -> dict:
    """The correlations of one split, for the labels as they are and for the labels permuted within site (all
    traits together, by `perm`)."""
    everyone = np.ones(len(site), dtype=bool)
    out = {}
    for tag in ("real", "perm"):
        Z, full, pats, strs = [], [], [], []
        for _, kind, lab in runs:
            l = lab if tag == "real" else lab.iloc[perm].reset_index(drop=True)
            za, na = trait_z(Hs, Hs2, kind, l, site, a_half, MIN_CARRIERS_HALF)
            zb, nb = trait_z(Hs, Hs2, kind, l, site, ~a_half, MIN_CARRIERS_HALF)
            Z.append(np.stack([za, zb]))
            pats.append((na + nb) / 2)
            strs.append((np.isfinite(za).sum() + np.isfinite(zb).sum()) / 2)
            if tag == "perm":
                full.append(trait_z(Hs, Hs2, kind, l, site, everyone, MIN_CARRIERS)[0])
        cr = [cross_rho(Z[i], Z[j]) for i, j in pair_idx]
        out[f"{tag}_split"] = np.array([c[0] for c in cr])
        out[f"{tag}_strings"] = np.array([c[1] for c in cr])
        out[f"{tag}_reliability"] = np.array([rho(z[0], z[1])[0] for z in Z])
        if tag == "real":
            out["patients_half"], out["strings_half"] = np.array(pats), np.array(strs)
        else:
            out["perm_same"] = np.array([rho(full[i], full[j])[0] for i, j in pair_idx])
    return out


def split_job(Hs, Hs2, runs, site, pair_idx, cohort: str, d: int) -> dict:
    """Split d: its halves and its permutation of the labels come from their own named seeds."""
    a_half = halves(site, seeds.rng("slidewas_x25_split", cohort=cohort, draw=d))
    perm = permuted_index(site, seeds.rng("slidewas_x25_perm", cohort=cohort, draw=d))
    return one_split(Hs, Hs2, runs, site, pair_idx, a_half, perm)


def nanmean_sd(a: np.ndarray) -> tuple:
    """Mean and SD (ddof 1) over the splits (axis 0), NaN left out; NaN where no split has a value."""
    n = np.isfinite(a).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(a, 0) / np.maximum(n, 1), np.nan)
        sd = np.where(n > 1, np.sqrt(np.nansum((a - mean) ** 2, 0) / np.maximum(n - 1, 1)), np.nan)
    return mean, sd


# ----------------------------------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    cfg = load_config()
    sm = step_dir(cfg, SUMMARY)
    tab = by_significance(pd.read_csv(sm / "runs.tsv", sep="\t"))
    pairs_path = step_dir(cfg, "x12_summary") / "pairs.tsv"
    pairs = pd.read_csv(pairs_path, sep="\t")
    kept = set(tab.run)
    pairs = pairs[pairs.a.isin(kept) & pairs.b.isin(kept) & pairs.rho_label.notna()].reset_index(drop=True)

    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    Hs, Hs2 = sparse_shares(H)
    del H
    site = co.patients.site.to_numpy()
    runs = load_runs(cfg, co, tab)
    check = check_against_scan(Hs, Hs2, runs, site, sm / "calls")
    print("z of the scan reproduced:", json.dumps({k: check[k] for k in ("max_abs_dz", "by_kind")}), flush=True)

    out = out_dir(cfg, STEP)
    pos = {r[0]: i for i, r in enumerate(runs)}
    pair_idx = [(pos[a], pos[b]) for a, b in zip(pairs.a, pairs.b)]
    res = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(split_job)(Hs, Hs2, runs, site, pair_idx, cfg["cohort"], d)
                                             for d in range(R))
    stack = {k: np.stack([r[k] for r in res]) for k in res[0]}

    split, split_sd = nanmean_sd(stack["real_split"])
    psplit, psplit_sd = nanmean_sd(stack["perm_split"])
    psame, psame_sd = nanmean_sd(stack["perm_same"])
    pt = pd.DataFrame({"a": pairs.a, "b": pairs.b, "rho_label": pairs.rho_label, "rho_z_same": pairs.rho_z,
                       "rho_split": split, "rho_split_sd": split_sd,
                       "strings_split": np.nanmean(stack["real_strings"], 0),
                       "perm_rho_same": psame, "perm_rho_same_sd": psame_sd,
                       "perm_rho_split": psplit, "perm_rho_split_sd": psplit_sd})
    rel, rel_sd = nanmean_sd(stack["real_reliability"])
    prel, prel_sd = nanmean_sd(stack["perm_reliability"])
    tt = pd.DataFrame({"run": [r[0] for r in runs], "kind": [r[1] for r in runs], "reliability": rel,
                       "reliability_sd": rel_sd, "perm_reliability": prel, "perm_reliability_sd": prel_sd,
                       "patients_half": stack["patients_half"].mean(0), "strings_half": stack["strings_half"].mean(0),
                       "calls_phenome": tab.calls_phenome.to_numpy()})

    called = set(tab.run[tab.calls_phenome > 0])
    task = set(tab.run[tab.category == TASKS]) | set(DUPLICATES.values())
    groups = {"all": np.ones(len(pt), dtype=bool),
              "traits_with_a_call": (pt.a.isin(called) & pt.b.isin(called)).to_numpy(),
              "task_runs": (pt.a.isin(task) & pt.b.isin(task)).to_numpy()}
    relmap = dict(zip(tt.run, tt.reliability))
    summary = {"splits": R, "traits": len(runs), "pairs": len(pt), "traits_with_a_call": len(called),
               "min_carriers_half": MIN_CARRIERS_HALF, "check_against_scan": check,
               "against_rho_label": {}, "perm_rho_split": {}, "named_pairs": {}}
    for g, m in groups.items():
        summary["against_rho_label"][g] = {c: association(pt.rho_label[m], pt[c][m]) for c in
                                           ("rho_z_same", "rho_split", "perm_rho_same", "perm_rho_split")}
        v = pt.perm_rho_split[m]
        summary["perm_rho_split"][g] = {"mean": float(v.mean()), "sd": float(v.std()),
                                        "max_abs": float(v.abs().max()),
                                        "sd_of_one_split_median": float(pt.perm_rho_split_sd[m].median())}
    for a, b in NAMED:
        r = pt[((pt.a == a) & (pt.b == b)) | ((pt.a == b) & (pt.b == a))].iloc[0]
        summary["named_pairs"][f"{a}, {b}"] = {
            "rho_label": float(r.rho_label), "rho_z_same": float(r.rho_z_same), "rho_split": float(r.rho_split),
            "rho_split_sd": float(r.rho_split_sd), "perm_rho_same": float(r.perm_rho_same),
            "perm_rho_split": float(r.perm_rho_split), "reliability_a": float(relmap[a]),
            "reliability_b": float(relmap[b]),
            "rho_split_over_root_reliabilities": float(r.rho_split / np.sqrt(relmap[a] * relmap[b]))}
    summary["reliability"] = {"traits_with_a_call": {"median": float(tt.reliability[tt.calls_phenome > 0].median()),
                                                     "min": float(tt.reliability[tt.calls_phenome > 0].min()),
                                                     "max": float(tt.reliability[tt.calls_phenome > 0].max())},
                              "traits_without_a_call": {"median": float(tt.reliability[tt.calls_phenome == 0].median()),
                                                        "min": float(tt.reliability[tt.calls_phenome == 0].min()),
                                                        "max": float(tt.reliability[tt.calls_phenome == 0].max())},
                              "permuted_labels": {"mean": float(tt.perm_reliability.mean()),
                                                  "max_abs": float(tt.perm_reliability.abs().max())}}
    summary["runtime_s"] = round(time.time() - t_start, 1)

    inputs = [sm / "runs.tsv", pairs_path, src, step_dir(cfg, "x12_labels") / "labels.parquet"]
    extra = {"step": STEP, "splits": R, "min_carriers_half": MIN_CARRIERS_HALF, "min_strings": MIN_STRINGS}
    pt.to_csv(out / "pairs.tsv", sep="\t", index=False, float_format="%.6g")
    tt.to_csv(out / "traits.tsv", sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(out / "splits.npz", a=pairs.a.to_numpy(str), b=pairs.b.to_numpy(str),
                        run=np.array([r[0] for r in runs]), **stack)
    for f in ("pairs.tsv", "traits.tsv", "splits.npz"):
        write_provenance(out / f, inputs, extra)
    write_json(out / "summary.json", summary, inputs, extra)
    pd.set_option("display.width", 220)
    print(tt.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "check_against_scan"}, indent=1))


if __name__ == "__main__":
    main()
