"""X31: what predicts replication, and how many independent signals the associations hold.

STRENGTH (`strength`)
  Does the strength of an association tell in advance whether it replicates? Two sets of associations:
  unseen sites, the associations of the 3 training folds checked in the held-out fold (x12_replication/strings), and
  independent cohorts, the phenome-wide TCGA associations of the 11 pairs of trait and cohort (x21_external/calls).
  Predictors: |z| of discovery, the string's TCGA carriers (log) and its orientation stability (x21). Outcomes: the
  association keeps its direction; it keeps it at one-sided p < 0.05; and, for the cohorts, it is testable (at least
  5 external carriers). Shares by quartile of |z| within each group (run, or pair), so that the mix of traits does not
  enter, and a logistic model with one intercept per group, with |z| standardised within the group.
CLUMP (`clump`)
  The phenome-wide associations of each trait, grouped as a GWAS clumps variants: in order of p, the strongest string
  leads, and every remaining associated string whose share correlates with the lead's at r^2 >= R2 joins it.
  Correlation is Pearson over the 1,062 patients (the share matrix of x12_phewas); Spearman as a check. The strings
  of all traits are grouped the same way, each by its smallest p.

    $PY -m slidewas.steps.x31_associations strength
    $PY -m slidewas.steps.x31_associations clump

Outputs: $S/x31_associations/{strength, clump}.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance

STEP = "x31_associations"
R2 = (0.1, 0.2, 0.5)
MAIN_R2 = 0.1


# ----------------------------------------------------------------------------------------------------- strength
def within_quartile(v: pd.Series, group: pd.Series) -> pd.Series:
    """Quartile (0-3) of v within each group, by rank (ties to the lower quartile)."""
    r = v.groupby(group).rank(method="first", pct=True)
    return np.minimum((r * 4).apply(np.ceil) - 1, 3).astype(int)


def standardise_within(v: pd.Series, group: pd.Series) -> pd.Series:
    g = v.groupby(group)
    return (v - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def quartile_table(d: pd.DataFrame, outcomes: list[str], name: str) -> pd.DataFrame:
    rows = []
    for q, g in d.groupby("q"):
        row = {"set": name, "quartile": int(q) + 1, "n": len(g), "abs_z_median": float(g.az.median())}
        for o in outcomes:
            row[o] = float(g[o].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def clogit(d: pd.DataFrame, outcome: str, predictors: list[str], name: str) -> pd.DataFrame:
    """Logistic model with one intercept per group (groups of hundreds to thousands, where the fixed-effects fit and
    the conditional one agree); groups whose outcome does not vary carry no information and are left out."""
    import statsmodels.api as sm
    d = d.dropna(subset=predictors + [outcome])
    d = d[d.groupby("group")[outcome].transform("nunique") > 1]
    G = pd.get_dummies(d.group, dtype=float)
    fit = sm.Logit(d[outcome].astype(int).to_numpy(),
                   pd.concat([d[predictors].astype(float), G], axis=1).to_numpy()).fit(disp=0, maxiter=200)
    k = len(predictors)
    ci = np.asarray(fit.conf_int())[:k]
    return pd.DataFrame({"set": name, "outcome": outcome, "term": predictors, "coef": fit.params[:k],
                         "lo": ci[:, 0], "hi": ci[:, 1], "p": fit.pvalues[:k], "n": len(d),
                         "groups": d.group.nunique()})


def cmd_strength():
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/strength")
    calls_dir = step_dir(cfg, "x13_summary_v3") / "calls"
    carriers = pd.concat([pd.read_parquet(f, columns=["idx", "carriers"]).assign(run=os.path.basename(f)[:-8])
                          for f in sorted(glob.glob(str(calls_dir / "*.parquet")))])
    ext_path = step_dir(cfg, "x21_external") / "calls.parquet"
    ext = pd.read_parquet(ext_path)
    stability = ext.groupby("idx").stability.first()

    held_path = step_dir(cfg, "x12_replication") / "strings.parquet"
    held = pd.read_parquet(held_path).merge(carriers, on=["run", "idx"], how="left")
    held = held.assign(group=held.run, az=held.z.abs(), logc=np.log(held.carriers),
                       stability=held.idx.map(stability))
    held["q"] = within_quartile(held.az, held.group)
    held["az_std"] = standardise_within(held.az, held.group)

    ph = ext[ext.called_phenome].copy()
    ph = ph.assign(group=ph.cohort + "|" + ph.trait, az=ph.z_sum.abs(), logc=np.log(ph.carriers),
                   replicated=ph.same_direction & (ph.p_one < 0.05))
    ph["az_std"] = standardise_within(ph.az, ph.group)
    ph["q"] = within_quartile(ph.az, ph.group)
    test = ph[ph.testable].copy()
    test["q"] = within_quartile(test.az, test.group)
    test["az_std"] = standardise_within(test.az, test.group)

    quart = pd.concat([quartile_table(held, ["same_direction", "replicated"], "unseen sites"),
                       quartile_table(ph, ["testable"], "cohorts, all"),
                       quartile_table(test, ["same_direction", "replicated"], "cohorts, testable")], ignore_index=True)
    preds = ["az_std", "logc", "stability"]
    models = pd.concat([clogit(held, "same_direction", preds, "unseen sites"),
                        clogit(held, "replicated", preds, "unseen sites"),
                        clogit(ph, "testable", preds, "cohorts, all"),
                        clogit(test, "same_direction", preds, "cohorts, testable"),
                        clogit(test, "replicated", preds, "cohorts, testable")], ignore_index=True)
    summ = {"unseen_sites": {"checked": int(len(held)), "runs": int(held.group.nunique())},
            "cohorts": {"associations": int(len(ph)), "testable": int(len(test)), "pairs": int(ph.group.nunique())},
            "quartiles": quart.to_dict("records")}
    inputs = [held_path, ext_path, *sorted(calls_dir.glob("*.parquet"))]
    for name, t in (("quartiles.tsv", quart), ("models.tsv", models)):
        t.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, {"step": "X31 strength"})
    write_json(out / "summary.json", summ, inputs, {"step": "X31 strength"})
    pd.set_option("display.width", 250)
    print(quart.round(3).to_string(index=False))
    print(models.round(4).to_string(index=False))


# ----------------------------------------------------------------------------------------------------- clump
def clump(order: np.ndarray, R2m: np.ndarray, r2: float) -> np.ndarray:
    """Lead of each item (positions into R2m, in the order given, strongest first): greedy clumping at r2."""
    lead = np.full(len(order), -1)
    left = list(range(len(order)))
    while left:
        i = left.pop(0)
        lead[i] = i
        rest = []
        for j in left:
            if R2m[order[i], order[j]] >= r2:
                lead[j] = i
            else:
                rest.append(j)
        left = rest
    return lead


def cmd_clump():
    from scipy import stats as st
    from slidewas.data import load_cohort
    from slidewas.steps.x12_phewas import MIN_CARRIERS
    from slidewas.words import string_shares
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/clump")
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    calls_dir = step_dir(cfg, "x13_summary_v3") / "calls"
    calls = pd.concat([pd.read_parquet(f).assign(run=os.path.basename(f)[:-8])
                       for f in sorted(glob.glob(str(calls_dir / "*.parquet")))])
    a = calls[calls.called_phenome].copy()
    U = np.unique(a.idx)
    pos = pd.Series(np.arange(len(U)), index=U)
    X = H[:, U]
    R2m = {"pearson": np.corrcoef(X.T) ** 2, "spearman": st.spearmanr(X).statistic ** 2}
    rows, per = [], []
    for method, M in R2m.items():
        for r2 in R2:
            n_sig = 0
            for run, g in a.groupby("run"):
                g = g.sort_values("p")
                lead = clump(pos[g.idx].to_numpy(), M, r2)
                k = int((lead == np.arange(len(lead))).sum())
                n_sig += k
                per.append({"method": method, "r2": r2, "run": run, "associations": len(g), "signals": k})
            best = a.groupby("idx").p.min().sort_values()
            lead = clump(pos[best.index].to_numpy(), M, r2)
            rows.append({"method": method, "r2": r2, "associations": len(a), "signals": n_sig,
                         "strings": len(U), "string_groups": int((lead == np.arange(len(lead))).sum())})
    tab, per = pd.DataFrame(rows), pd.DataFrame(per)
    iu = np.triu_indices(len(U), 1)
    summ = {"associations": int(len(a)), "strings": int(len(U)), "main_r2": MAIN_R2,
            "pairs_r2_ge_main": {m: float((M[iu] >= MAIN_R2).mean()) for m, M in R2m.items()},
            "table": tab.to_dict("records")}
    inputs = [src, *sorted(calls_dir.glob("*.parquet"))]
    for name, t in (("clump.tsv", tab), ("traits.tsv", per)):
        t.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, {"step": "X31 clump"})
    write_json(out / "summary.json", summ, inputs, {"step": "X31 clump"})
    print(tab.to_string(index=False))
    print(per[(per.method == "pearson") & (per.r2 == MAIN_R2)].sort_values("associations", ascending=False)
          .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["strength", "clump"])
    a = ap.parse_args()
    {"strength": cmd_strength, "clump": cmd_clump}[a.what]()
