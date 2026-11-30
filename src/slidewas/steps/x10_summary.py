"""X10.2-X10.3: T5 macro AUROC, the exact test per run, and the table.

    $D/envs/aim1/bin/python -m slidewas.steps.x10_summary     (torch lives in the aim1 environment)

X15: `--codes PATH --tag TAG` makes the same three files (scores.tsv, t5_macro.json, exact.tsv) for the runs of
`x15_tasks_<TAG>` on the strings of that codes array, in the step `x15_exact_<TAG>`. Without them it reads
`x10_tasks` and writes `x10_summary`.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aim1 import seeds
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.refs import raw_predictions
from slidewas.steps import x9_permtest as x9
from slidewas.steps.x10_tasks import T5_CLASSES, cohort_for, names, shares, tasks_step


def t5_macro(cfg, S, tasks="x10_tasks"):
    """Macro AUROC of the four class scores, against A0 mean pooling and ABMIL (mean over seeds of the macro)."""
    sc = {c: pd.read_csv(S / tasks / f"T5_{c}" / "scores.tsv", sep="\t", index_col="patient_id") for c in T5_CLASSES}
    idx = sc[T5_CLASSES[0]].index
    Y = np.stack([sc[c].loc[idx, "y"].to_numpy() for c in T5_CLASSES], 1).astype(int)
    Sc = np.stack([sc[c].loc[idx, "score"].to_numpy() for c in T5_CLASSES], 1)
    refs = {}
    for agg in ("abmil", "mean"):
        refs[agg] = np.stack([raw_predictions(cfg, agg, task="T5", score_col=f"score_{c}", positive=c)[0]
                              .loc[idx].drop(columns="y").to_numpy() for c in T5_CLASSES], 1)   # (n, 4, seeds)

    def macro(Y, s, idx):
        return np.mean([roc_auc_score(Y[idx, j], s[idx, j]) for j in range(4)])

    def ref_macro(R, idx):
        return np.mean([macro(Y, R[:, :, k], idx) for k in range(R.shape[2])])

    allx = np.arange(len(Y))
    rng = seeds.rng(cfg["bootstrap"]["purpose"], cohort=cfg["cohort"], arm="x10_m3_T5_macro")
    out = {"n": len(Y), "auroc": macro(Y, Sc, allx), **{f"auroc_{a}": ref_macro(R, allx) for a, R in refs.items()}}
    boot, diffs = [], {a: [] for a in refs}
    while len(boot) < cfg["bootstrap"]["n"]:
        i = rng.integers(0, len(Y), len(Y))
        if (Y[i].min(0) == Y[i].max(0)).any():
            continue
        a = macro(Y, Sc, i)
        boot.append(a)
        for n, R in refs.items():
            diffs[n].append(a - ref_macro(R, i))
    out["ci95"] = np.quantile(boot, [0.025, 0.975]).tolist()
    for n, d in diffs.items():
        out[f"diff_{n}"] = out["auroc"] - out[f"auroc_{n}"]
        out[f"diff_{n}_ci95"] = np.quantile(d, [0.025, 0.975]).tolist()
    return out


def exact(cfg, name, codes=None):
    """The X9 test on a run, full cohort, B = 1,000,000; Bonferroni on twice the one-sided p."""
    co = cohort_for(cfg, name)
    H, _ = shares(cfg, co, codes)
    y, site = co.patients.y.to_numpy(), co.patients.site.to_numpy()
    rows = x9.tested(y, site, np.flatnonzero(co.labelled()))
    cols = np.flatnonzero((H[rows] > 0).sum(0) >= x9.MIN_CARRIERS)
    res, pv, X = x9.run(H, rows, cols, y, site, x9.B_FULL, seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=f"x10_{name}", draw=0))
    W = len(cols)
    z, zr = res["z"][:W], res["z"][W:]
    a = x9.ALPHA / W
    s, r = pv["p_two"][:W] <= a, pv["p_two"][W:] <= a
    both = s & r & (np.sign(z) == np.sign(zr))
    return {"run": name, "patients": len(rows), "positives": int(y[rows].sum()), "strings_tested": W,
            "lambda_sum": x9.lam(pv["p"][:W]), "calls_sum": int(s.sum()), "enriched": int((s & (z > 0)).sum()),
            "depleted": int((s & (z < 0)).sum()), "calls_rank": int(r.sum()), "calls_both": int(both.sum())}


def main(codes_path=None, tag=None):
    if (codes_path is None) != (tag is None):
        raise ValueError("--codes and --tag go together.")
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    tasks = tasks_step(tag)
    out = out_dir(cfg, "x10_summary" if tag is None else f"x15_exact_{tag}")
    codes = None if codes_path is None else np.load(codes_path)
    sums = [S / tasks / n / "summary.json" for n in names()]
    rows = []
    for n, f in zip(names(), sums):
        s = json.load(open(f))
        a = s["association_score"]
        rows.append({"run": n, "auroc": a["auroc"], "lo": a["ci95"][0], "hi": a["ci95"][1], "p_threshold": a["p_threshold"],
                     "mean": a["auroc_mean"], "diff_mean": a["diff_mean"], "diff_mean_lo": a["diff_mean_ci95"][0],
                     "diff_mean_hi": a["diff_mean_ci95"][1], "abmil": a["auroc_abmil"], "diff_abmil": a["diff_abmil"],
                     "diff_abmil_lo": a["diff_abmil_ci95"][0], "diff_abmil_hi": a["diff_abmil_ci95"][1],
                     "fdr_hits": sum(f["fdr_hits"] for f in s["folds"]),
                     "same_direction": s["pooled_replication"]["share_same_direction"],
                     "strings_scanned_mean": float(np.mean([f["n_scanned"] for f in s["folds"]]))})
    extra = {"step": "X10.3" if tag is None else f"X15 {tag}"}
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "scores.tsv", sep="\t", index=False)
    write_provenance(out / "scores.tsv", sums, extra)
    macro = t5_macro(cfg, S, tasks)
    (out / "t5_macro.json").write_text(json.dumps(macro, indent=2) + "\n")
    write_provenance(out / "t5_macro.json", sums, extra)
    print(tab.round(3).to_string(index=False)); print(json.dumps(macro, indent=2))
    ex_in = [S / "x4_strings" / "m3" / "string_id.npy"] if tag is None else [codes_path]
    ex = pd.DataFrame([exact(cfg, n, codes) for n in names()])
    ex.to_csv(out / "exact.tsv", sep="\t", index=False)
    write_provenance(out / "exact.tsv", ex_in, {**extra, "B": x9.B_FULL})
    print(ex.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes")
    ap.add_argument("--tag")
    a = ap.parse_args()
    main(a.codes, a.tag)
