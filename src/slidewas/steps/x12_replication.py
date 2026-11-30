"""X12.7: replication of the calls of every run in unseen patients and sites.

X9.3's rule, for the 14 X10 runs and the 32 PheWAS labels. For each outer fold k:
  discovery  the label's patients in the three training folds of k (not k, not the inner-validation fold k + 1),
             in the sites that can inform the label within them (`x12_labels.tested_mask`); strings with >= 20
             carriers among them; the exact test (B_DISC draws, share and rank sums; residuals recomputed on these
             patients); calls: both sums at Bonferroni 5 % within the fold, one sign (X12's rule), and the share sum
             alone (X9.3's rule);
  test       the label's patients of fold k, in sites that can inform it within fold k; each call tested with the
             share sum (B_TEST draws); replicated = the same sign and a one-sided p < 0.05 in the call's direction.
Pooled over the five folds. Each site sits in one fold, so the test patients come from sites the discovery never saw.

    $D/envs/aim1/bin/python -m slidewas.steps.x12_replication
"""
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import general_moments, p_values, perm_test, site_ranks
from slidewas.steps.x10_tasks import cohort_for, names
from slidewas.steps.x12_labels import tested_mask
from slidewas.words import string_shares

B_DISC, B_TEST, ALPHA, MIN_CARRIERS, N_FOLDS = 1_000_000, 100_000, 0.05, 20, 5
DEV = "cuda:0"


def residual(kind, s, v):
    return spa.residual_binary(v["y"], s) if kind == "binary" else spa.residuals(kind, s, **v)


def subset(lab: pd.DataFrame, kind: str, keep: np.ndarray, site: np.ndarray):
    """Patients of `keep` that the label can be tested on, and its values on them."""
    sub = lab.where(pd.Series(keep, index=lab.index), np.nan)
    rows = np.flatnonzero(tested_mask(kind, sub, site))
    if kind == "survival":
        return rows, {"time": lab.time.to_numpy()[rows], "event": lab.event.to_numpy()[rows]}
    return rows, {"y": lab.y.to_numpy()[rows]}


def run_one(name, kind, lab, fold, site, H, cohort):
    folds, out, per = [], [], []
    for k in range(N_FOLDS):
        train = np.isin(fold, [f for f in range(N_FOLDS) if f not in (k, (k + 1) % N_FOLDS)])
        rows, v = subset(lab, kind, train, site)
        cols = np.flatnonzero((H[rows] > 0).sum(0) >= MIN_CARRIERS)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        W = len(cols)
        res = perm_test(np.hstack([X, site_ranks(X, s)]), residual(kind, s, v), s, B_DISC,
                        seeds.seed("slidewas_x12_rep", cohort=cohort, arm=f"{name}_discovery", draw=k),
                        blocks=[slice(0, W), slice(W, 2 * W)], device=DEV, moments=general_moments)
        pv = p_values(res)
        z, zr = res["z"][:W], res["z"][W:]
        call_sum = pv["p_two"][:W] <= ALPHA / W
        call_both = call_sum & (pv["p_two"][W:] <= ALPHA / W) & (np.sign(z) == np.sign(zr))
        te, vt = subset(lab, kind, fold == k, site)
        hits = np.flatnonzero(call_sum)
        rec = {"run": name, "kind": kind, "fold": k, "patients_discovery": len(rows), "patients_test": len(te),
               "strings_tested": W, "calls_both": int(call_both.sum()), "calls_sum": int(call_sum.sum())}
        if len(hits) and len(te) > 2:
            st = site[te]
            rr = perm_test(H[np.ix_(te, cols[hits])], residual(kind, st, vt), st, B_TEST,
                           seeds.seed("slidewas_x12_rep", cohort=cohort, arm=f"{name}_test", draw=k), device=DEV,
                           moments=general_moments)
            rp = p_values(rr)
            sgn = np.sign(z[hits])
            same = np.sign(np.nan_to_num(rr["z"])) == sgn
            rep = same & (np.where(sgn > 0, rp["p_upper"], rp["p_lower"]) < ALPHA)
            per.append(pd.DataFrame({"run": name, "fold": k, "idx": cols[hits], "z": z[hits],
                                     "called_both": call_both[hits], "test_z": rr["z"], "same_direction": same,
                                     "replicated": rep}))
        folds.append(rec)
    return folds, per


def main():
    cfg = load_config()
    out = out_dir(cfg, "x12_replication")
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet")
    counts = pd.read_csv(lab_dir / "counts.tsv", sep="\t").query("floor_pass")
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()
    fold = co.patients.outer_fold.to_numpy()
    runs = []
    for n in names():
        c = cohort_for(cfg, n)
        if not (c.patients.patient_id.to_numpy() == co.patients.patient_id.to_numpy()).all():
            raise ValueError(f"{n}: the patients are in another order.")
        runs.append((n, "binary", pd.DataFrame({"y": c.patients.y.to_numpy()})))
    for r in counts.itertuples():
        if r.kind == "survival":
            runs.append((r.label, r.kind, pd.DataFrame({"time": labels[f"{r.label}_time"], "event": labels[f"{r.label}_event"]})))
        else:
            runs.append((r.label, r.kind, pd.DataFrame({"y": labels[r.label]})))
    folds, per = [], []
    for name, kind, lab in runs:
        f, p = run_one(name, kind, lab, fold, site, H, cfg["cohort"])
        folds += f
        per += p
        g = pd.DataFrame(f)
        print(name, "calls (both sums) per fold", g.calls_both.tolist(), flush=True)
    folds = pd.DataFrame(folds)
    per = pd.concat(per, ignore_index=True) if per else pd.DataFrame()
    summ = []
    for name, kind, _ in runs:
        g = per[per.run == name] if len(per) else per
        row = {"run": name, "kind": kind, "calls_both": int(folds[folds.run == name].calls_both.sum()),
               "calls_sum": int(folds[folds.run == name].calls_sum.sum())}
        for rule, m in (("both", g.called_both if len(g) else []), ("sum", np.ones(len(g), dtype=bool))):
            h = g[np.asarray(m, dtype=bool)] if len(g) else g
            row[f"{rule}_same_direction"] = float(h.same_direction.mean()) if len(h) else np.nan
            row[f"{rule}_replicated_p05"] = float(h.replicated.mean()) if len(h) else np.nan
            row[f"{rule}_n_same"] = int(h.same_direction.sum()) if len(h) else 0
        summ.append(row)
    summ = pd.DataFrame(summ)
    inputs = [src, lab_dir / "labels.parquet"]
    for f, df in (("folds.tsv", folds), ("summary.tsv", summ)):
        df.to_csv(out / f, sep="\t", index=False)
        write_provenance(out / f, inputs, {"step": "X12.7", "B_disc": B_DISC, "B_test": B_TEST})
    per.to_parquet(out / "strings.parquet", index=False)
    write_provenance(out / "strings.parquet", inputs, {"step": "X12.7"})
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
