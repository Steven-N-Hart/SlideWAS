"""X11.3: does ABMIL absorb site, and what does SlideWAS show of it?

(a) Site in the score beyond the label: partial R² of site for the ranked score within each test fold (SlideWAS of
    X10, A0 ABMIL, A0 mean pooling), patient bootstrap within fold, and a null with site permuted within label and fold.
(b) Site in the slide representation: cross-validated site prediction within each test fold from ABMIL's pooled
    embedding (X11.2), the mean raw embedding and the 3-byte shares.
(c) The X10 score split into the strings that mark site and the others.

    $D/envs/aim1/bin/python -m slidewas.steps.x11_site     (after x11_attention)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aim1 import seeds
from slidewas.agree import partial_r2_site
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.refs import raw_predictions
from slidewas.stats import auroc
from slidewas.steps.x10_tasks import cohort_for, names, shares
from slidewas.steps.x11_attention import TASKS as BINARY

N_BOOT, N_NULL, MIN_SITE_A, MIN_SITE_B = 2000, 200, 5, 10
METHODS = ("slidewas", "abmil", "mean")


def run_scores(cfg, name):
    """The test scores of the three methods for one run, with fold, label and site."""
    S = Path(cfg["paths"]["S"])
    sc = pd.read_csv(S / "x10_tasks" / name / "scores.tsv", sep="\t", index_col="patient_id")
    task, cls = (name[:2], name[3:]) if name.startswith("T5_") else (name, None)
    for agg in ("abmil", "mean"):
        w = raw_predictions(cfg, agg, task=task, score_col=f"score_{cls}" if cls else "score_1", positive=cls)[0]
        w = w.loc[sc.index]
        if not (w.y.to_numpy() == sc.y.to_numpy()).all():
            raise ValueError(f"{name}: the {agg} labels differ from X10's.")
        sc[agg] = w.drop(columns="y").mean(1)
    sc = sc.rename(columns={"score": "slidewas"})
    folds = pd.read_csv(cfg["paths"]["folds"], sep="\t").set_index("patient_id")
    sc["site"] = folds.site.loc[sc.index].to_numpy()
    return sc


def fold_r2(d):
    """Patient-weighted mean over folds of the partial R² of site, for each method."""
    out, n = {m: 0.0 for m in METHODS}, 0
    for _, g in d.groupby("fold"):
        for m in METHODS:
            out[m] += len(g) * partial_r2_site(g[m].to_numpy(), g.y.to_numpy(), g.site.to_numpy())
        n += len(g)
    return {m: v / n for m, v in out.items()}


def site_in_score(cfg, name):
    sc = run_scores(cfg, name)
    keep = sc.groupby(["fold", "site"]).y.transform("size") >= MIN_SITE_A
    d = sc[keep].reset_index()
    est = fold_r2(d)
    rng = seeds.rng("slidewas_x11_boot", cohort=cfg["cohort"], arm=f"x11_site_{name}")
    groups = [g.index.to_numpy() for _, g in d.groupby("fold")]
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        boot.append(fold_r2(d.loc[idx]))
    boot = pd.DataFrame(boot)
    rng0 = seeds.rng("slidewas_x11_site_null", cohort=cfg["cohort"], arm=f"x11_site_{name}")
    null = []
    for _ in range(N_NULL):
        dn = d.copy()
        for _, g in d.groupby(["fold", "y"]):
            dn.loc[g.index, "site"] = rng0.permutation(g.site.to_numpy())
        null.append(fold_r2(dn))
    null = pd.DataFrame(null)
    rec = {"run": name, "patients": len(d), "patients_left_out": int((~keep).sum()),
           "sites": int(d.groupby(["fold", "site"]).ngroups)}
    for m in METHODS:
        rec[f"r2_{m}"] = est[m]
        rec[f"r2_{m}_lo"], rec[f"r2_{m}_hi"] = np.quantile(boot[m], [0.025, 0.975])
        rec[f"null_{m}_mean"], rec[f"null_{m}_q95"] = null[m].mean(), np.quantile(null[m], 0.95)
    for m in ("abmil", "mean"):
        diff = boot[m] - boot["slidewas"]
        rec[f"diff_{m}"] = est[m] - est["slidewas"]
        rec[f"diff_{m}_lo"], rec[f"diff_{m}_hi"] = np.quantile(diff, [0.025, 0.975])
    return rec


def site_accuracy(F, site, seed):
    """Balanced accuracy of cross-validated site prediction from features F."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return balanced_accuracy_score(site, cross_val_predict(clf, F, site, cv=cv))


def site_in_representation(cfg, att_dir, H, co):
    fold = co.patients.outer_fold.to_numpy()
    site = co.patients.site.to_numpy()
    raw = np.load(att_dir / "raw_mean.npy")
    rows = []
    for k in range(cfg["n_folds"]):
        idx = np.flatnonzero(fold == k)
        counts = pd.Series(site[idx]).value_counts()
        big = set(counts[counts >= MIN_SITE_B].index)
        idx = idx[np.isin(site[idx], list(big))]
        if len(big) < 2:
            continue
        seed = seeds.seed("slidewas_x11_site_cv", cohort=cfg["cohort"], arm="x11_site", draw=k) % (2 ** 31)
        s = site[idx]
        base = {"fold": k, "patients": len(idx), "sites": len(big), "chance": 1 / len(big)}
        rows.append({**base, "representation": "raw_mean", "task": "-", "balanced_accuracy": site_accuracy(raw[idx], s, seed)})
        rows.append({**base, "representation": "shares_3byte", "task": "-",
                     "balanced_accuracy": site_accuracy(H[idx], s, seed)})
        for t in BINARY:
            pooled = np.load(att_dir / f"{t}_pooled.npy", mmap_mode="r")
            acc = np.mean([site_accuracy(np.asarray(pooled[k, j])[idx], s, seed) for j in range(pooled.shape[1])])
            rows.append({**base, "representation": "abmil_pooled", "task": t, "balanced_accuracy": acc})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def split_score(cfg, name):
    co = cohort_for(cfg, name)
    H, _ = shares(cfg, co)
    S = Path(cfg["paths"]["S"]) / "x10_tasks" / name
    scan = pd.read_parquet(S / "scan.parquet")
    t = json.load(open(S / "summary.json"))["association_score"]["p_threshold"]
    ref = pd.read_csv(S / "scores.tsv", sep="\t", index_col="patient_id")
    parts, n_sel, n_site = [], 0, 0
    for k in range(cfg["n_folds"]):
        te = np.flatnonzero(co.test_mask(k))
        sel = scan[(scan.fold == k) & (scan.p < t) & scan.converged]
        C = H[np.ix_(te, sel.idx.to_numpy())] * sel.slope.to_numpy()
        m = sel.site_fdr_pass.to_numpy()
        absC = np.abs(C).sum(1)
        parts.append(pd.DataFrame({"patient_id": co.patients.patient_id.to_numpy()[te], "fold": k,
                                   "y": co.patients.y.to_numpy()[te].astype(int), "full": C.sum(1),
                                   "site_part": C[:, m].sum(1), "other_part": C[:, ~m].sum(1),
                                   "site_abs_share": np.where(absC > 0, np.abs(C[:, m]).sum(1) / np.where(absC > 0, absC, 1), np.nan)}))
        n_sel += len(sel)
        n_site += int(m.sum())
    d = pd.concat(parts).set_index("patient_id")
    err = float(np.abs(d.full - ref.score.loc[d.index]).max())
    if err > 1e-6 * max(1.0, float(np.abs(ref.score).max())):
        raise ValueError(f"{name}: the split score does not add up to X10's score (max error {err}).")
    return {"run": name, "p_threshold": t, "strings_used": n_sel, "strings_marking_site": n_site,
            "auroc_full": auroc(d.y, d.full), "auroc_site_part": auroc(d.y, d.site_part),
            "auroc_other_part": auroc(d.y, d.other_part), "site_abs_share_mean": float(d.site_abs_share.mean()),
            "max_error_vs_x10": err}


def main():
    cfg = load_config()
    out = out_dir(cfg, "x11_site")
    att_dir = step_dir(cfg, "x11_attention")
    S = Path(cfg["paths"]["S"])
    x10 = [S / "x10_tasks" / n / f for n in names() for f in ("scores.tsv", "scan.parquet")]

    a = pd.DataFrame([site_in_score(cfg, n) for n in names()])
    a.to_csv(out / "score_site.tsv", sep="\t", index=False)
    write_provenance(out / "score_site.tsv", x10, {"step": "X11.3a", "n_boot": N_BOOT, "n_null": N_NULL})
    print(a.round(4).to_string(index=False), flush=True)

    c = pd.DataFrame([split_score(cfg, n) for n in names()])
    c.to_csv(out / "split_score.tsv", sep="\t", index=False)
    write_provenance(out / "split_score.tsv", x10, {"step": "X11.3c"})
    print(c.round(3).to_string(index=False), flush=True)

    co = cohort_for(cfg, "T2")
    H, inp = shares(cfg, co)
    b = site_in_representation(cfg, att_dir, H, co)
    b.to_csv(out / "representation_site.tsv", sep="\t", index=False)
    write_provenance(out / "representation_site.tsv", inp + [att_dir / "raw_mean.npy"] +
                     [att_dir / f"{t}_pooled.npy" for t in BINARY], {"step": "X11.3b"})
    w = b.assign(wa=b.balanced_accuracy * b.patients, wc=b.chance * b.patients)
    bsum = w.groupby(["representation", "task"])[["wa", "wc", "patients"]].sum()
    bsum = pd.DataFrame({"balanced_accuracy": bsum.wa / bsum.patients, "chance": bsum.wc / bsum.patients}).reset_index()
    print(bsum.round(3).to_string(index=False))

    t2 = a.set_index("run").loc["T2"]
    summary = {
        "t2_diff_abmil_minus_slidewas": [t2.diff_abmil, t2.diff_abmil_lo, t2.diff_abmil_hi],
        "runs_abmil_above_slidewas_interval_excludes_0": int((a.diff_abmil_lo > 0).sum()),
        "runs_abmil_below_slidewas_interval_excludes_0": int((a.diff_abmil_hi < 0).sum()),
        "runs": len(a),
        "absorbs_site_supported_t2": bool(t2.diff_abmil_lo > 0),
        "representation": bsum.to_dict("records")}
    write_json(out / "summary.json", summary, [out / "score_site.tsv", out / "representation_site.tsv"],
               {"step": "X11.3 summary"})
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
