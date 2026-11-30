"""X9: an exact test of each string's patient shares against ER.

Each patient's tiles become shares over the strings (one vote per patient). T = the sum of a string's shares over
the ER-positive patients, against its distribution when ER is permuted within site; the rank version (van Elteren)
alongside. Calls: Bonferroni 5 % on twice the one-sided exact p; the Westfall-Young max-|z| rule is also kept in
the tables. In order, for 3-byte then 2-byte PQ strings:
  X9.1 calibration: 100 label vectors permuted within site, B = 10,000 each; at most 10 may give a max-|z| call,
       and the λ of the p of the calls;
  X9.2 the full cohort, B = 1,000,000; comparison with the X4 scan;
  X9.3 replication: discovery on the scan's training patients of fold k, then the same direction and a one-sided
       p < 0.05 in fold k.

    $D/envs/aim1/bin/python -m slidewas.steps.x9_permtest        (torch lives in the aim1 environment)
"""
import json
import resource
import time

import numpy as np
import pandas as pd
from scipy import stats as st

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import (by_reject, p_values, perm_test, site_ranks, stratified_difference)
from slidewas.stats import bh_q, bh_reject, informative, permute_within
from slidewas.words import string_shares

OUT = "x9_permtest_v3"   # Bonferroni on twice the one-sided p, with a discovery B large enough for it
CODES = {"m3": "3-byte PQ (pq_m3b8)", "m2": "2-byte PQ (pq_b8)"}
B_FULL, B_NULL, N_NULL, B_DISC, B_TEST = 1_000_000, 10_000, 100, 1_000_000, 100_000
MIN_CARRIERS, ALPHA, NULL_MAX_ANY = 20, 0.05, 10
DEV = "cuda:1"


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def lam(p):
    return float(np.median(st.chi2.isf(np.clip(p, 1e-300, 1), 1)) / st.chi2.ppf(0.5, 1))


def tested(y, site, rows):
    """The rows (labelled patients) of sites with both ER classes."""
    return rows[informative(y[rows].astype(int), site[rows])]


def run(H, rows, cols, y, site, B, seed):
    """Share sum and rank sum of the columns `cols` over the patients `rows`."""
    X = H[np.ix_(rows, cols)]
    W = len(cols)
    res = perm_test(np.hstack([X, site_ranks(X, site[rows])]), y[rows], site[rows], B, seed,
                    blocks=[slice(0, W), slice(W, 2 * W)], device=DEV)
    return res, p_values(res), X


def calibration(H, rows, cols, y, site, cfg, code):
    out = []
    for r in range(N_NULL):
        yn = y.copy()
        yn[rows] = permute_within(y[rows], site[rows], seeds.rng("slidewas_x9_null", cohort=cfg["cohort"], arm=code, draw=r))
        _, pv, _ = run(H, rows, cols, yn, site, B_NULL,
                       seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=f"{code}_null", draw=r))
        W = len(cols)
        out.append({"replicate": r, "fwer_calls_sum": int((pv["p_fwer"][:W] <= ALPHA).sum()),
                    "fwer_calls_rank": int((pv["p_fwer"][W:] <= ALPHA).sum()),
                    "bh_calls_sum": int(bh_reject(pv["p"][:W], ALPHA).sum()), "lambda_sum": lam(pv["p"][:W]),
                    "lambda_rank": lam(pv["p"][W:]), "lambda_two_sum": lam(pv["p_two"][:W]),
                    "lambda_two_rank": lam(pv["p_two"][W:]),
                    "bh_two_calls_sum": int(bh_reject(pv["p_two"][:W], ALPHA).sum())})
    return pd.DataFrame(out)


def full_table(H, rows, cols, y, site, strings, cfg, code):
    res, pv, X = run(H, rows, cols, y, site, B_FULL, seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=code, draw=0))
    W = len(cols)
    yr, sr = y[rows].astype(int), site[rows]
    pos, neg = X[yr == 1].mean(0), X[yr == 0].mean(0)
    s = strings.set_index("idx").loc[cols]
    df = pd.DataFrame({
        "idx": cols, "string": s.string.to_numpy(), "code": s.code.to_numpy(), "tiles": s.tiles.to_numpy(),
        "carriers": (X > 0).sum(0), "mean_share_pos": pos, "mean_share_neg": neg,
        "enrichment": pos / np.where(neg > 0, neg, np.nan), "site_difference": stratified_difference(X, yr, sr),
        "z_sum": res["z"][:W], "p_sum": pv["p"][:W], "p_fwer_sum": pv["p_fwer"][:W],
        "z_rank": res["z"][W:], "p_rank": pv["p"][W:], "p_fwer_rank": pv["p_fwer"][W:]})
    df["q_bh_sum"] = bh_q(df.p_sum.to_numpy())
    df["by_sum"] = by_reject(df.p_sum.to_numpy(), ALPHA)
    df["q_bh_rank"] = bh_q(df.p_rank.to_numpy())
    df["maxz_called"] = df.p_fwer_sum <= ALPHA                       # Westfall-Young max-|z|
    df["maxz_called_both"] = df.maxz_called & (df.p_fwer_rank <= ALPHA) & (np.sign(df.z_sum) == np.sign(df.z_rank))
    df["p_two_sum"], df["p_two_rank"] = pv["p_two"][:W], pv["p_two"][W:]
    df["q_bh_two_sum"], df["q_bh_two_rank"] = bh_q(df.p_two_sum.to_numpy()), bh_q(df.p_two_rank.to_numpy())
    df["by_two_sum"] = by_reject(df.p_two_sum.to_numpy(), ALPHA)
    df["called"] = df.p_two_sum <= ALPHA / W                          # the call: Bonferroni
    df["called_rank"] = df.p_two_rank <= ALPHA / W
    df["called_both"] = df.called & df.called_rank & (np.sign(df.z_sum) == np.sign(df.z_rank))
    return df, res["max_abs"]


def replication(H, y, site, co, cfg, code, x4scan):
    rows_out, per_string = [], []
    nf = cfg["n_folds"]
    for k in range(nf):
        tr = tested(y, site, np.flatnonzero(co.train_mask(k, nf)))
        cols = np.flatnonzero((H[tr] > 0).sum(0) >= MIN_CARRIERS)
        res, pv, _ = run(H, tr, cols, y, site, B_DISC,
                         seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=f"{code}_discovery", draw=k))
        W = len(cols)
        z = res["z"][:W]
        bh = bh_reject(pv["p_two"][:W], ALPHA)
        fw = pv["p_two"][:W] <= ALPHA / W
        te = tested(y, site, np.flatnonzero(co.test_mask(k)))
        hits = cols[bh]
        rres = perm_test(H[np.ix_(te, hits)], y[te], site[te], B_TEST,
                         seeds.seed("slidewas_x9_perm", cohort=cfg["cohort"], arm=f"{code}_test", draw=k), device=DEV)
        rp = p_values(rres)
        sgn = np.sign(z[bh])
        same = np.sign(np.nan_to_num(rres["z"])) == sgn
        rep = same & (np.where(sgn > 0, rp["p_upper"], rp["p_lower"]) < ALPHA)
        fw_h = fw[bh]
        g = x4scan[x4scan.fold == k]
        common = np.intersect1d(cols, g.idx.to_numpy())
        x4_hits = np.intersect1d(g[g.fdr_pass & g.converged].idx.to_numpy(), common)
        x9_hits = np.intersect1d(hits, common)
        both = np.intersect1d(x4_hits, x9_hits)
        rows_out.append({
            "fold": k, "patients_discovery": len(tr), "patients_test": len(te), "strings_tested": W,
            "bh_calls": int(bh.sum()), "fwer_calls": int(fw.sum()),
            "bh_same_direction": float(same.mean()) if len(hits) else None,
            "bh_replicated_p05": float(rep.mean()) if len(hits) else None,
            "fwer_same_direction": float(same[fw_h].mean()) if fw_h.any() else None,
            "fwer_replicated_p05": float(rep[fw_h].mean()) if fw_h.any() else None,
            "strings_tested_by_both": len(common), "x4_hits": len(x4_hits), "x9_bh_hits": len(x9_hits),
            "both": len(both), "jaccard": len(both) / max(1, len(np.union1d(x4_hits, x9_hits)))})
        per_string.append(pd.DataFrame({"fold": k, "idx": hits, "z": z[bh], "fwer": fw_h, "test_z": rres["z"],
                                        "same_direction": same, "replicated": rep}))
        print(code, "fold", k, json.dumps(rows_out[-1]), flush=True)
    return pd.DataFrame(rows_out), pd.concat(per_string, ignore_index=True)


def main():
    cfg = load_config()
    out = out_dir(cfg, OUT)
    co = load_cohort(cfg)
    y, site = co.patients.y.to_numpy(), co.patients.site.to_numpy()
    lab = np.flatnonzero(co.labelled())
    t0 = time.time()
    summary = {}
    for code, label in CODES.items():
        src = step_dir(cfg, "x4_strings") / code
        d = out / code
        d.mkdir()
        strings = pd.read_csv(src / "strings.tsv", sep="\t")
        H, kept = string_shares(np.load(src / "string_id.npy").astype(np.int64), co.tile_patient, len(co.patients),
                                cfg["scan"]["min_carriers"])
        if not (len(kept) == len(strings) and (kept == strings.string_id.to_numpy()).all()):
            raise ValueError(f"The shares of {code} do not reproduce X4's strings.tsv.")
        rows = tested(y, site, lab)
        cols = np.flatnonzero((H[rows] > 0).sum(0) >= MIN_CARRIERS)
        inputs = [src / "string_id.npy", src / "strings.tsv"]
        info = {"code": label, "patients": len(rows), "sites": int(len(np.unique(site[rows]))),
                "er_positive": int(y[rows].sum()), "strings_tested": len(cols)}
        print(code, info, flush=True)

        cal = calibration(H, rows, cols, y, site, cfg, code)
        cal.to_csv(d / "calibration.tsv", sep="\t", index=False)
        write_provenance(d / "calibration.tsv", inputs, {"step": "X9.1", "B": B_NULL, "n": N_NULL})
        n_any = int((cal.fwer_calls_sum > 0).sum())
        info["calibration"] = {"replicates_with_any_fwer_call_sum": n_any,
                               "replicates_with_any_fwer_call_rank": int((cal.fwer_calls_rank > 0).sum()),
                               "replicates_with_any_bh_call_sum": int((cal.bh_calls_sum > 0).sum()),
                               "lambda_sum_median": float(cal.lambda_sum.median()),
                               "lambda_rank_median": float(cal.lambda_rank.median()),
                               "lambda_two_sum_median": float(cal.lambda_two_sum.median()),
                               "lambda_two_rank_median": float(cal.lambda_two_rank.median()),
                               "replicates_with_any_bh_two_call_sum": int((cal.bh_two_calls_sum > 0).sum()),
                               "passes": n_any <= NULL_MAX_ANY}
        print(code, "calibration", info["calibration"], round(time.time() - t0), flush=True)
        if not info["calibration"]["passes"]:
            summary[code] = info
            continue

        df, max_abs = full_table(H, rows, cols, y, site, strings, cfg, code)
        df.to_csv(d / "full.tsv", sep="\t", index=False)
        write_provenance(d / "full.tsv", inputs, {"step": "X9.2", "B": B_FULL})
        np.save(d / "max_abs_null.npy", max_abs.astype(np.float32))
        top = df[df.called_both].assign(slope_sd=df.z_sum, median_p=df.p_two_sum)
        top = top.reindex(top.z_sum.abs().sort_values(ascending=False).index)
        top.to_csv(d / "top_hits.tsv", sep="\t", index=False)
        write_provenance(d / "top_hits.tsv", [d / "full.tsv"], {"step": "X9.5", "rule": "called_both, by |z| within each direction"})
        x4top = pd.read_csv(src / "top_hits.tsv", sep="\t")
        x4_all5 = set(x4top[x4top.folds_hit == cfg["n_folds"]].idx)
        called = set(df[df.called].idx)
        info["full"] = {
            "lambda_sum": lam(df.p_sum.to_numpy()), "lambda_rank": lam(df.p_rank.to_numpy()),
            "calls_sum": int(df.called.sum()), "calls_both": int(df.called_both.sum()),
            "calls_sum_enriched": int((df.called & (df.z_sum > 0)).sum()),
            "calls_sum_depleted": int((df.called & (df.z_sum < 0)).sum()),
            "calls_rank": int(df.called_rank.sum()),
            "calls_rank_enriched": int((df.called_rank & (df.z_rank > 0)).sum()),
            "calls_both_enriched": int((df.called_both & (df.z_sum > 0)).sum()),
            "bh_two_calls_sum": int((df.q_bh_two_sum <= ALPHA).sum()),
            "bh_two_calls_sum_enriched": int(((df.q_bh_two_sum <= ALPHA) & (df.z_sum > 0)).sum()),
            "by_two_calls_sum": int(df.by_two_sum.sum()),
            "bh_two_calls_rank": int((df.q_bh_two_rank <= ALPHA).sum()),
            "bh_two_calls_rank_enriched": int(((df.q_bh_two_rank <= ALPHA) & (df.z_rank > 0)).sum()),
            "maxz_calls_sum": int(df.maxz_called.sum()),
            "maxz_calls_sum_enriched": int((df.maxz_called & (df.z_sum > 0)).sum()),
            "bh_calls_sum_first_rule": int((df.q_bh_sum <= ALPHA).sum()),
            "tiles_in_called_strings": float(df[df.called].tiles.sum()),
            "fwer_threshold_abs_z_sum": float(np.quantile(max_abs[:, 0], 1 - ALPHA)),
            "fwer_threshold_abs_z_rank": float(np.quantile(max_abs[:, 1], 1 - ALPHA)),
            "x4_hits_in_all_5_folds": len(x4_all5), "of_which_called": len(x4_all5 & called)}
        print(code, "full", info["full"], round(time.time() - t0), f"{peak_gb():.1f} GB", flush=True)

        folds, per_string = replication(H, y, site, co, cfg, code, pd.read_parquet(src / "scan.parquet"))
        folds.to_csv(d / "replication.tsv", sep="\t", index=False)
        per_string.to_parquet(d / "replication_strings.parquet", index=False)
        for f in (d / "replication.tsv", d / "replication_strings.parquet"):
            write_provenance(f, inputs + [src / "scan.parquet"], {"step": "X9.3", "B_discovery": B_DISC, "B_test": B_TEST})
        info["replication_pooled"] = {
            "bh_hits": len(per_string), "same_direction": float(per_string.same_direction.mean()),
            "replicated_p05": float(per_string.replicated.mean()),
            "fwer_hits": int(per_string.fwer.sum()),
            "fwer_same_direction": float(per_string[per_string.fwer].same_direction.mean()),
            "fwer_replicated_p05": float(per_string[per_string.fwer].replicated.mean())}
        summary[code] = info
        print(code, "replication", info["replication_pooled"], round(time.time() - t0), flush=True)
    write_json(out / "summary.json", summary, [], {"step": "X9.5", "seconds": time.time() - t0, "peak_gb": peak_gb()})
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
