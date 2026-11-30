"""X12.3-X12.5: the bars of the cheap null, the PheWAS tables, the chain check and the costs.

Reads `x12_phewas`, `x12_exact`, `x11_overlap`, `x12_abmil`, `x12_cost` and the logs. Writes `$S/x12_summary`.

    $PY -m slidewas.steps.x12_summary
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x10_tasks import names as x10_names

ALPHA = 0.05
B_FULL, B_DEEP = 1_000_000, 100_000_000
MIN_DRAWS, P_MAX = 100, 0.01


def exact_p(ge, le, z, B):
    """Twice the one-sided Monte Carlo p in the observed direction, its draws beyond."""
    up = z >= 0
    cnt = np.where(up, ge, le)
    return np.minimum(1.0, 2 * (1 + cnt) / (B + 1)), cnt


def accuracy_rows(spa_tab, ex, B, kind, label, source):
    """e = log10(p_saddlepoint / p_exact) and the normal analogue on the strings with exact p <= 0.01 and >= 100
    draws beyond, for the share and rank sums."""
    out = []
    m = spa_tab.merge(ex, on="idx", suffixes=("", "_ex"))
    for stat in ("sum", "rank"):
        if f"ge_{stat}" in m:
            pe, cnt = exact_p(m[f"ge_{stat}"].to_numpy(), m[f"le_{stat}"].to_numpy(), m[f"z_{stat}"].to_numpy(), B)
        else:                                            # X11.1 kept p_two only: draws beyond = p_two / 2 (B + 1) - 1
            pe = m[f"p_two_{stat}_ex"].to_numpy()
            cnt = np.round(pe / 2 * (B + 1) - 1)
        sel = (cnt >= MIN_DRAWS) & (pe <= P_MAX)
        e = np.log10(m[f"p_two_{stat}"].to_numpy()[sel] / pe[sel])
        en = np.log10(m[f"p_norm_{stat}"].to_numpy()[sel] / pe[sel])
        out.append(pd.DataFrame({"label": label, "kind": kind, "source": source, "stat": stat,
                                 "idx": m.idx.to_numpy()[sel], "p_exact": pe[sel], "e_spa": e, "e_norm": en}))
    return out


def deep_rows(spa_tab, deep, kind, label):
    out = []
    for stat in ("sum", "rank"):
        d = deep[deep.stat == stat].merge(spa_tab[["idx", f"p_two_{stat}", f"p_norm_{stat}", f"z_{stat}"]], on="idx")
        pe, cnt = exact_p(d["ge"].to_numpy(), d["le"].to_numpy(), d["z"].to_numpy(), B_DEEP)
        sel = (cnt >= MIN_DRAWS) & (pe <= P_MAX)
        out.append(pd.DataFrame({"label": label, "kind": kind, "source": "exact_1e8", "stat": stat,
                                 "idx": d.idx.to_numpy()[sel], "p_exact": pe[sel],
                                 "e_spa": np.log10(d[f"p_two_{stat}"].to_numpy()[sel] / pe[sel]),
                                 "e_norm": np.log10(d[f"p_norm_{stat}"].to_numpy()[sel] / pe[sel])}))
    return out


def bars_accuracy(acc):
    rows = []
    for (kind, stat), g in acc.groupby(["kind", "stat"]):
        for meth in ("spa", "norm"):
            e = g[f"e_{meth}"]
            r = {"kind": kind, "stat": stat, "method": meth, "strings": len(g),
                 "median_abs": float(e.abs().median()), "p95_abs": float(e.abs().quantile(0.95)),
                 "share_anticons_1.5x": float((e < -np.log10(1.5)).mean()), "median_e": float(e.median()),
                 "min_e": float(e.min()), "max_e": float(e.max()),
                 "deepest_p_exact": float(g.p_exact.min())}
            r["pass"] = bool(r["median_abs"] <= 0.05 and r["p95_abs"] <= np.log10(2) and r["share_anticons_1.5x"] <= 0.01)
            rows.append(r)
    return pd.DataFrame(rows)


def bars_null(nulls):
    rows = []
    for kind, g in nulls.groupby("kind"):
        r = {"kind": kind, "null_scans": len(g), "share_scans_any_call": float((g.calls_both > 0).mean())}
        for meth in ("spa", "norm"):
            for stat in ("sum", "rank"):
                for t in (1e-3, 1e-4, 1e-5):
                    obs = g[f"{meth}_{stat}_p<{t:g}"].sum()
                    r[f"{meth}_{stat}_ratio_p<{t:g}"] = float(obs / (g.strings.sum() * t))
                r[f"{meth}_{stat}_lambda_median"] = float(g[f"{meth}_{stat}_lambda"].median())
                r[f"{meth}_{stat}_share_scans_bonf_call"] = float((g[f"{meth}_{stat}_any"] > 0).mean())
        r["pass"] = bool(r["share_scans_any_call"] <= 0.08 and all(
            r[f"spa_{s}_ratio_p<{t:g}"] <= 1.33 for s in ("sum", "rank") for t in (1e-3, 1e-4)))
        rows.append(r)
    return pd.DataFrame(rows)


def time_log(path):
    """User + system CPU seconds and wall seconds from a /usr/bin/time -v log."""
    s = Path(path).read_text()
    u = float(re.search(r"User time \(seconds\): ([\d.]+)", s).group(1))
    k = float(re.search(r"System time \(seconds\): ([\d.]+)", s).group(1))
    w = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", s).group(1).split(":")
    wall = sum(float(x) * 60 ** i for i, x in enumerate(reversed(w)))
    return {"cpu_s": u + k, "wall_s": wall}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    out = out_dir(cfg, "x12_summary")
    ph, ex = step_dir(cfg, "x12_phewas"), step_dir(cfg, "x12_exact")
    counts = pd.read_csv(step_dir(cfg, "x12_labels") / "counts.tsv", sep="\t").query("floor_pass")
    kinds = dict(zip(counts.label, counts.kind))
    tabs = {k: pd.read_parquet(ph / "labels" / f"{k}.parquet") for k in counts.label}
    summary = {}

    tim = pd.read_csv(ph / "timing.tsv", sep="\t")

    # ---- X12.3 (a) accuracy against the exact test
    acc = []
    for k, t in tabs.items():
        acc += accuracy_rows(t, pd.read_parquet(ex / "labels" / f"{k}.parquet"), B_FULL, kinds[k], k, "exact_1e6")
        f = ex / "deep" / f"{k}.parquet"
        if f.is_file():
            acc += deep_rows(t, pd.read_parquet(f), kinds[k], k)
    x11 = step_dir(cfg, "x11_overlap")
    for n in x10_names():
        t = pd.read_parquet(ph / "x10_runs" / f"{n}.parquet")
        e = pd.read_parquet(x11 / f"{n}.parquet")[["idx", "z_sum", "p_two_sum", "p_two_rank"]]
        e = e.rename(columns={"z_sum": "z_sum_x11", "p_two_sum": "p_two_sum_ex", "p_two_rank": "p_two_rank_ex"})
        acc += accuracy_rows(t, e, B_FULL, "binary", n, "x11_exact_1e6")
    acc = pd.concat(acc, ignore_index=True)
    acc.to_parquet(out / "accuracy.parquet", index=False)
    ba = bars_accuracy(acc)
    ba.to_csv(out / "bars_accuracy.tsv", sep="\t", index=False)
    by_source = bars_accuracy(acc.assign(kind=acc.kind + ":" + acc.source))
    by_source.to_csv(out / "accuracy_by_source.tsv", sep="\t", index=False)

    # ---- X12.3 (c) calibration
    nulls = pd.read_parquet(ph / "null.parquet")
    bn = bars_null(nulls)
    bn.to_csv(out / "bars_null.tsv", sep="\t", index=False)
    per_label_null = nulls.groupby("label").agg(scans=("draw", "size"), scans_with_call=("calls_both", lambda s: int((s > 0).sum())),
                                                spa_sum_lambda=("spa_sum_lambda", "median"),
                                                norm_sum_lambda=("norm_sum_lambda", "median"))
    per_label_null.to_csv(out / "null_by_label.tsv", sep="\t")
    passed = {}
    for kind in ("binary", "continuous", "survival"):
        a = ba[(ba.kind == kind) & (ba.method == "spa")]
        n = bn[bn.kind == kind]
        passed[kind] = bool(len(a) == 2 and a["pass"].all() and len(n) == 1 and n["pass"].iloc[0])
    summary["null_passes"] = passed

    # ---- X12.4 PheWAS. A kind whose null passed (a) and (c) uses the saddlepoint
    # p, with calls within the label and phenome-wide; a kind that failed uses the exact test at B = 10^6, with calls
    # within the label only. The saddlepoint calls of every label are kept alongside.
    M = sum(len(t) for t in tabs.values())
    rows = []
    for k, t in tabs.items():
        e = pd.read_parquet(ex / "labels" / f"{k}.parquet")
        if not (e.idx.to_numpy() == t.idx.to_numpy()).all():
            raise ValueError(f"{k}: the exact test and the saddlepoint scan tested other strings.")
        m = len(t)
        same = np.sign(t.z_sum) == np.sign(t.z_rank)
        for stat in ("sum", "rank"):
            t[f"p_exact_{stat}"] = exact_p(e[f"ge_{stat}"].to_numpy(), e[f"le_{stat}"].to_numpy(), t[f"z_{stat}"].to_numpy(),
                                           B_FULL)[0]
        spa_label = t.called_label
        spa_pw = (t.p_two_sum <= ALPHA / M) & (t.p_two_rank <= ALPHA / M) & same
        ex_label = (t.p_exact_sum <= ALPHA / m) & (t.p_exact_rank <= ALPHA / m) & same
        primary = "saddlepoint" if passed[kinds[k]] else "exact_1e6"
        t["called_primary"] = spa_label if primary == "saddlepoint" else ex_label
        t["called_phenome"] = spa_pw if primary == "saddlepoint" else False
        t["called_spa_phenome"] = spa_pw
        t["called_exact_label"] = ex_label
        tabs[k] = t
        c = counts.set_index("label").loc[k]
        tl = tim.set_index("label").loc[k]
        rows.append({"label": k, "category": c.category, "kind": c.kind, "tested": int(c.tested), "strings": m,
                     "primary": primary, "lambda_sum": float(tl.lambda_sum), "lambda_rank": float(tl.lambda_rank),
                     "calls_label": int(t.called_primary.sum()),
                     "calls_label_pos": int((t.called_primary & (t.z_sum > 0)).sum()),
                     "calls_label_neg": int((t.called_primary & (t.z_sum < 0)).sum()),
                     "calls_phenome": int(t.called_phenome.sum()),
                     "calls_label_spa": int(spa_label.sum()), "calls_label_exact": int(ex_label.sum()),
                     "calls_phenome_spa": int(spa_pw.sum()),
                     "max_abs_dz_exact": float(np.nanmax(np.abs(t.z_sum - e.z_sum))),
                     "min_p_sum_spa": float(t.p_two_sum.min()), "min_p_rank_spa": float(t.p_two_rank.min()),
                     "spa_failed": int((~t.spa_ok_sum).sum() + (~t.spa_ok_rank).sum()),
                     "norm_calls_label_sum": int((t.p_norm_sum <= ALPHA / m).sum())})
    phewas = pd.DataFrame(rows)
    for k, t in tabs.items():
        t.to_parquet(out / f"phewas_{k}.parquet", index=False)
    phewas.to_csv(out / "phewas.tsv", sep="\t", index=False)
    summary["phewas"] = {"labels": len(tabs), "strings_tested_total": M, "phenome_threshold": ALPHA / M,
                         "labels_with_phenome_call": int((phewas.calls_phenome > 0).sum()),
                         "labels_with_label_call": int((phewas.calls_label > 0).sum()),
                         "labels_with_label_call_spa": int((phewas.calls_label_spa > 0).sum()),
                         "labels_with_phenome_call_spa": int((phewas.calls_phenome_spa > 0).sum()),
                         "agreement_spa_exact_label_calls": {
                             "both": int(sum((t.called_label & t.called_exact_label).sum() for t in tabs.values())),
                             "spa_only": int(sum((t.called_label & ~t.called_exact_label).sum() for t in tabs.values())),
                             "exact_only": int(sum((~t.called_label & t.called_exact_label).sum() for t in tabs.values()))}}

    # chain check: ER_ihc, PR_ihc, pN_positive against X11.1 z
    chk = {}
    for k, task in (("ER_ihc", "T2"), ("PR_ihc", "T3"), ("pN_positive", "T11")):
        a = tabs[k].merge(pd.read_parquet(x11 / f"{task}.parquet")[["idx", "z_sum", "called_both"]], on="idx",
                          suffixes=("", "_x11"))
        chk[k] = {"task": task, "strings": len(a), "strings_x11": len(pd.read_parquet(x11 / f"{task}.parquet")),
                  "max_abs_dz": float(np.nanmax(np.abs(a.z_sum - a.z_sum_x11))),
                  "calls_label_spa": int(a.called_label.sum()), "calls_label_exact": int(a.called_exact_label.sum()),
                  "calls_x11": int(a.called_both.sum()),
                  "jaccard_exact_x11": float((a.called_exact_label & a.called_both).sum() /
                                             max(1, (a.called_exact_label | a.called_both).sum())),
                  "jaccard_spa_x11": float((a.called_label & a.called_both).sum() /
                                           max(1, (a.called_label | a.called_both).sum()))}
    summary["chain_check"] = chk

    # z correlations between all runs (32 labels and 14 X10 runs)
    zs = {k: t.set_index("idx").z_sum for k, t in tabs.items()}
    for n in x10_names():
        zs[n] = pd.read_parquet(x11 / f"{n}.parquet").set_index("idx").z_sum
    Z = pd.DataFrame(zs)
    lab = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet")
    keys = list(zs)
    aim1 = pd.read_parquet(cfg["paths"]["labels"]).set_index("patient_id").reindex(lab.patient_id)
    vals = {}
    for k in keys:
        if k in kinds:
            v = lab[k] if kinds[k] != "survival" else lab[f"{k}_event"]
        elif k.startswith("T5_"):
            v = (aim1["T5"].astype(object) == k[3:]).astype(float).where(aim1["T5"].notna())
        else:
            v = aim1[k].astype("Float64").astype(float)
        vals[k] = pd.Series(np.asarray(v, dtype=float), index=lab.patient_id)
    V = pd.DataFrame(vals)
    pairs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            m = Z[[a, b]].dropna()
            vv = V[[a, b]].dropna()
            pairs.append({"a": a, "b": b, "strings": len(m), "rho_z": spearmanr(m[a], m[b])[0],
                          "rho_label": spearmanr(vv[a], vv[b])[0] if len(vv) > 10 else np.nan, "patients": len(vv)})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(out / "pairs.tsv", sep="\t", index=False)
    ok = pairs.rho_label.notna()
    summary["z_vs_label_correlation"] = {"pairs": int(ok.sum()),
                                         "spearman": float(spearmanr(pairs.rho_z[ok], pairs.rho_label[ok])[0])}

    # ---- X12.5 costs
    et = pd.read_csv(ex / "timing.tsv", sep="\t")
    run = json.loads((ph / "run.json").read_text())
    cost = {"saddlepoint_cpu_s_per_label": {k: {"median": float(g.cpu_s.median()), "min": float(g.cpu_s.min()),
                                                "max": float(g.cpu_s.max())} for k, g in tim.groupby("kind")},
            "saddlepoint_cpu_s_median_all": float(tim.cpu_s.median()),
            "load_strings_and_shares_cpu_s": run["load_strings_and_shares_cpu_s"],
            "exact_1e6_gpu_s_per_label_median": float(et.gpu_wall_s.median())}
    deepf = ex / "deep_timing.json"
    if deepf.is_file():
        cost["exact_1e8_deep"] = json.loads(deepf.read_text())
    logs = S / "logs" / "x12"
    for v in ("full", "noperm"):
        f = logs / f"x12_cost_{v}.log"
        if f.is_file() and "Exit status: 0" in f.read_text():
            cost[f"x10_chain_T2_{v}"] = time_log(f)
    ab = step_dir(cfg, "x12_abmil") if (S / "x12_abmil" / "fits.tsv").is_file() else None
    if ab is not None:
        fits = pd.read_csv(ab / "fits.tsv", sep="\t")
        cost["abmil_fit_gpu_s"] = {"median": float(fits.seconds.median()), "mean": float(fits.seconds.mean()),
                                   "min": float(fits.seconds.min()), "max": float(fits.seconds.max()),
                                   "fits": len(fits), "epochs_median": float(fits.epochs_run.median())}
        cost["abmil_summary"] = json.loads((ab / "summary.json").read_text())
    reg = []
    W = Path(cfg["paths"]["W"]) / "runs" / "v2"
    for f in W.glob("registry_*.tsv"):
        reg.append(pd.read_csv(f, sep="\t"))
    r = pd.concat(reg)
    r = r[(r.encoder == "conch_v15") & (r.aggregator == "abmil") & (r.arm == "A0") & r.task.str.match(r"^T\d+$")
          & (r.status == "complete")].drop_duplicates("run_key")
    sec = (pd.to_datetime(r.end) - pd.to_datetime(r.start)).dt.total_seconds()
    cost["aim1_registry_abmil_wall_s"] = {"fits": len(r), "median": float(sec.median()), "mean": float(sec.mean()),
                                          "gpu": "H200 NVL, 4 fits per GPU", "fits_per_task": int(r.groupby("task").size().median())}
    m_med = float(np.median([len(t) for t in tabs.values()]))
    table_rows = []
    for L in (1, 32, 1_000, 10_000):
        need_B = 2 * m_med * L / ALPHA
        row = {"labels": L, "saddlepoint_cpu_h": L * cost["saddlepoint_cpu_s_median_all"] / 3600,
               "exact_B_needed": need_B,
               "exact_gpu_h_at_B_needed": L * cost["exact_1e6_gpu_s_per_label_median"] * need_B / B_FULL / 3600}
        if "x10_chain_T2_full" in cost:
            row["x10_chain_cpu_h"] = L * cost["x10_chain_T2_full"]["cpu_s"] / 3600
        if "abmil_fit_gpu_s" in cost:
            row["abmil_recipe_gpu_h"] = L * 40 * cost["abmil_fit_gpu_s"]["median"] / 3600
        table_rows.append(row)
    pd.DataFrame(table_rows).to_csv(out / "cost_table.tsv", sep="\t", index=False)
    summary["cost"] = cost

    inputs = [ph / "timing.tsv", ex / "timing.tsv", ph / "null.parquet"]
    write_json(out / "summary.json", summary, inputs, {"step": "X12.3-X12.5"})
    for f in ("bars_accuracy.tsv", "bars_null.tsv", "phewas.tsv", "pairs.tsv", "cost_table.tsv"):
        write_provenance(out / f, inputs, {"step": "X12.3-X12.5"})
    pd.set_option("display.width", 250)
    print(ba.to_string(index=False))
    print(bn.T.to_string())
    print(phewas.to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("null_passes", "phewas", "chain_check", "z_vs_label_correlation")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
