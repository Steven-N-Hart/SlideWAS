"""X11.1: do the same strings carry findings across tasks?

For each of the 14 runs of X10, the X10.2 exact test again (same patients, strings, seed, B), keeping each string's
z and call. For each pair of runs: the Spearman correlation of z, the shared calls and their signs, and the phi of
the labels; a null from 100 label vectors permuted within site (z exact under each). Also the Jaccard of the T2 calls
under the seeds of X9 and X10.

    $D/envs/aim1/bin/python -m slidewas.steps.x11_overlap        (torch lives in the aim1 environment)
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aim1 import seeds
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import null_moments
from slidewas.stats import permute_within
from slidewas.steps import x9_permtest as x9
from slidewas.steps.x10_tasks import cohort_for, names, shares

N_NULL = 100
KNOWN = [("T1", "T8", 1), ("T2", "T3", 1), ("T2", "T5_LumA", 1), ("T2", "T5_Basal", -1), ("T6", "T5_Basal", 1)]


def run_one(cfg, name):
    """The X10.2 test of one run with per-string results, and the z of 100 permuted label vectors."""
    co = cohort_for(cfg, name)
    H, _ = shares(cfg, co)
    y, site = co.patients.y.to_numpy(), co.patients.site.to_numpy()
    rows = x9.tested(y, site, np.flatnonzero(co.labelled()))
    cols = np.flatnonzero((H[rows] > 0).sum(0) >= x9.MIN_CARRIERS)
    res, pv, X = x9.run(H, rows, cols, y, site, x9.B_FULL,
                        seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=f"x10_{name}", draw=0))
    W = len(cols)
    a = x9.ALPHA / W
    z, zr = res["z"][:W], res["z"][W:]
    s, r = pv["p_two"][:W] <= a, pv["p_two"][W:] <= a
    tab = pd.DataFrame({"idx": cols, "z_sum": z, "z_rank": zr, "p_two_sum": pv["p_two"][:W],
                        "p_two_rank": pv["p_two"][W:], "called_sum": s, "called_rank": r,
                        "called_both": s & r & (np.sign(z) == np.sign(zr))})
    yr, sr = y[rows].astype(float), site[rows]
    E, sd = null_moments(X, yr, sr)
    sd = np.where(sd > 0, sd, np.nan)
    Z0 = np.empty((N_NULL, W), dtype=np.float32)
    for b in range(N_NULL):
        yp = permute_within(yr, sr, seeds.rng("slidewas_x11_null", cohort=cfg["cohort"], arm=name, draw=b))
        Z0[b] = (yp @ X - E) / sd
    return tab, Z0, co.patients.y.to_numpy()


def pair_row(na, nb, ta, tb, z0b, ya, yb):
    m = ta.merge(tb, on="idx", suffixes=("_a", "_b"))
    ok = m.z_sum_a.notna() & m.z_sum_b.notna()
    m = m[ok]
    rho = spearmanr(m.z_sum_a, m.z_sum_b)[0]
    pos_b = pd.Series(np.arange(len(tb)), index=tb.idx).loc[m.idx].to_numpy()
    null = np.array([spearmanr(m.z_sum_a, z0b[i, pos_b])[0] for i in range(len(z0b))])
    both = m.called_both_a & m.called_both_b
    same = (np.sign(m.z_sum_a[both]) == np.sign(m.z_sum_b[both])).mean() if both.any() else np.nan
    lab = ~np.isnan(ya) & ~np.isnan(yb)
    phi = float(np.corrcoef(ya[lab], yb[lab])[0, 1])
    return {"run_a": na, "run_b": nb, "strings_both": int(len(m)), "rho_z": rho,
            "null_lo": float(np.quantile(null, 0.025)), "null_hi": float(np.quantile(null, 0.975)),
            "null_sd": float(null.std()), "calls_a": int(m.called_both_a.sum()), "calls_b": int(m.called_both_b.sum()),
            "calls_both": int(both.sum()), "same_sign": same,
            "jaccard_calls": int(both.sum()) / max(1, int((m.called_both_a | m.called_both_b).sum())),
            "patients_both": int(lab.sum()), "phi": phi}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    out = out_dir(cfg, "x11_overlap")
    ref = pd.read_csv(step_dir(cfg, "x10_summary") / "exact.tsv", sep="\t").set_index("run")
    src = [S / "x4_strings" / "m3" / "string_id.npy"]
    tabs, nulls, labels, checks = {}, {}, {}, []
    for n in names():
        tab, Z0, y = run_one(cfg, n)
        tabs[n], nulls[n], labels[n] = tab, Z0, y
        tab.to_parquet(out / f"{n}.parquet")
        write_provenance(out / f"{n}.parquet", src, {"step": f"X11.1 {n}", "B": x9.B_FULL})
        np.save(out / f"{n}_null_z.npy", Z0)
        c = {"run": n, "calls_sum": int(tab.called_sum.sum()), "calls_both": int(tab.called_both.sum()),
             "x10_calls_sum": int(ref.loc[n, "calls_sum"]), "x10_calls_both": int(ref.loc[n, "calls_both"])}
        c["equal"] = c["calls_sum"] == c["x10_calls_sum"] and c["calls_both"] == c["x10_calls_both"]
        checks.append(c)
        print(c, flush=True)
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "check_x10.tsv", sep="\t", index=False)
    write_provenance(out / "check_x10.tsv", src, {"step": "X11.1 check against X10.2"})

    pairs = pd.DataFrame([pair_row(a, b, tabs[a], tabs[b], nulls[b], labels[a], labels[b])
                          for a, b in itertools.combinations(names(), 2)])
    pairs["outside_null"] = (pairs.rho_z < pairs.null_lo) | (pairs.rho_z > pairs.null_hi)
    pairs.to_csv(out / "pairs.tsv", sep="\t", index=False)
    write_provenance(out / "pairs.tsv", src, {"step": "X11.1 pairs"})

    key = pairs.set_index(["run_a", "run_b"])
    known = []
    for a, b, sign in KNOWN:
        r = key.loc[(a, b)] if (a, b) in key.index else key.loc[(b, a)]
        m = tabs[a].merge(tabs[b], on="idx", suffixes=("_a", "_b"))
        both = m.called_both_a & m.called_both_b
        expected = (np.sign(m.z_sum_a[both]) * np.sign(m.z_sum_b[both]) == sign).mean() if both.any() else np.nan
        known.append({"run_a": a, "run_b": b, "expected_sign": sign, "calls_both": int(both.sum()),
                      "share_expected_sign": expected, "rho_z": r.rho_z, "null_lo": r.null_lo, "null_hi": r.null_hi,
                      "phi": r.phi})
    known = pd.DataFrame(known)
    known.to_csv(out / "known_pairs.tsv", sep="\t", index=False)
    write_provenance(out / "known_pairs.tsv", src, {"step": "X11.1 known pairs"})

    x9t = pd.read_csv(step_dir(cfg, "x9_permtest_v3") / "m3" / "full.tsv", sep="\t")
    a, b = set(x9t.idx[x9t.called_both]), set(tabs["T2"].idx[tabs["T2"].called_both])
    seed_check = {"x9_calls_both": len(a), "x11_t2_calls_both": len(b), "both": len(a & b),
                  "jaccard": len(a & b) / len(a | b), "same_strings_tested": bool(
                      set(x9t.idx) == set(tabs["T2"].idx))}
    summary = {"checks_equal_x10": bool(checks.equal.all()),
               "spearman_rho_z_vs_phi": float(spearmanr(pairs.rho_z, pairs.phi)[0]),
               "pairs_outside_null": int(pairs.outside_null.sum()), "pairs": len(pairs),
               "known_pairs": known.to_dict("records"), "monte_carlo_seed_t2": seed_check}
    write_json(out / "summary.json", summary, src + [step_dir(cfg, "x9_permtest_v3") / "m3" / "full.tsv"],
               {"step": "X11.1 summary"})
    print(json.dumps(summary, indent=2, default=float))
    print(pairs.sort_values("rho_z").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
