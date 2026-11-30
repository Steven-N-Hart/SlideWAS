"""X13.1-X13.2: the calls of the runs (`x13_runs`) under X13's rules, the phenome-wide level over all of them,
the bars of the check at the line, and each run's replication (X12.7) under its rule.

Rules (X13.1): binary runs, the share sum alone (saddlepoint); continuous labels, both sums with one sign
(saddlepoint); survival labels, both exact sums at 10^6 with one sign, within the run only. Reading (X13.2): a kind
keeps its phenome-wide calls if its saddlepoint passes the check at the line, or if it is conservative there (no
measured string has a saddlepoint p below its exact p): a p that is too large cannot make a false call. Otherwise the
kind loses its phenome-wide calls.

Each trait is counted once (`x13_runs.DUPLICATES` left out). The check at the line uses the strings `x13_line` drew
around the line in its provenance (strings within a factor 3 of it); the line here must lie inside that band. Also
the correlation of string z against trait correlation over the pairs of the kept runs (x12_summary's pairs.tsv).
Writes `$S/<x13_runs.SUMMARY>`.

    $PY -m slidewas.steps.x13_summary
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x12_summary import MIN_DRAWS, exact_p
from slidewas.steps.x13_line import SKIP, STATS, selection
from slidewas.steps.x13_runs import ALPHA, DUPLICATES, SUMMARY, band, level, runs, tables

RULE = {"binary": "share sum, saddlepoint", "continuous": "both sums, saddlepoint",
        "survival": "both sums, exact 10^6 (within the run only)"}


def calls(kind, t, thr):
    """The run's p (plotted), its calls within the run and its phenome-wide calls by the saddlepoint."""
    m = len(t)
    same = np.sign(t.z_sum) == np.sign(t.z_rank)
    if kind == "binary":
        p = t.p_two_sum
        return p, p <= ALPHA / m, p <= thr
    if kind == "continuous":
        both = lambda a: (t.p_two_sum <= a) & (t.p_two_rank <= a) & same
        return t.p_two_sum, both(ALPHA / m), both(thr)
    within = (t.p_exact_sum <= ALPHA / m) & (t.p_exact_rank <= ALPHA / m) & same
    return t.p_exact_sum, within, pd.Series(False, index=t.index)


def line_bars(line):
    rows = []
    for key, g in [((k,), g) for k, g in line.groupby("kind")] + list(line.groupby(["kind", "stat"])):
        e = g.e[g.measured]
        r = {"kind": key[0], "stat": key[1] if len(key) > 1 else "all", "strings_checked": len(g),
             "strings_measured": len(e), "median_abs": float(e.abs().median()), "p95_abs": float(e.abs().quantile(0.95)),
             "share_too_small_1.5x": float((e < -np.log10(1.5)).mean()), "median_e": float(e.median()),
             "min_e": float(e.min()), "max_e": float(e.max()),
             "called_spa_not_exact": int((g.called_spa & ~g.called_exact).sum()),
             "called_exact_not_spa": int((~g.called_spa & g.called_exact).sum())}
        r["pass"] = bool(r["median_abs"] <= 0.05 and r["p95_abs"] <= np.log10(2) and r["share_too_small_1.5x"] <= 0.01)
        rows.append(r)
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a proportion."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def replication(rep, kind):
    """X12.7 under the run's rule: the share sum alone for binary runs (X9.3), both sums otherwise; the share keeping
    its direction with its 95 % interval and a two-sided binomial test against 0.5 (X12.7's reading)."""
    pre = "sum" if kind == "binary" else "both"
    n, k = int(rep[f"calls_{pre}"]), int(rep[f"{pre}_n_same"])
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return {"rep_calls": n, "rep_same_direction": rep[f"{pre}_same_direction"], "rep_n_same": k,
            "rep_ci_lo": lo, "rep_ci_hi": hi, "rep_binom_p": binomtest(k, n).pvalue if n else np.nan,
            "rep_replicated_p05": rep[f"{pre}_replicated_p05"]}


def line_threshold(S: Path) -> tuple:
    """The line `x13_line` drew its band around (every part's provenance), and those provenance files."""
    prov = sorted((S / "x13_line").glob("part*/timing.tsv.provenance.json"))
    thr = {json.loads(f.read_text())["extra"]["threshold"] for f in prov}
    if len(thr) != 1:
        raise ValueError(f"The parts of the check at the line were drawn around different lines: {thr}.")
    return thr.pop(), prov


def concordance(pairs: pd.DataFrame, kept) -> dict:
    """Spearman of string-z correlation against trait correlation over the pairs of kept runs."""
    p = pairs[pairs.a.isin(kept) & pairs.b.isin(kept) & pairs.rho_label.notna()]
    return {"pairs": int(len(p)), "spearman": float(spearmanr(p.rho_z, p.rho_label)[0])}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    out = out_dir(cfg, SUMMARY)
    (out / "calls").mkdir()
    info = runs(cfg)
    tabs = tables(cfg)
    M, thr = level(tabs)

    # ---- X13.2 the check at the line, drawn around the line of x13_line
    thr_line, line_prov = line_threshold(S)
    if not band(np.array([thr]), thr_line)[0]:
        raise ValueError(f"The line {thr:.3g} is outside the band checked around {thr_line:.3g}.")
    sel = selection(cfg, tabs, info, thr_line)
    parts = sorted((S / "x13_line").glob("part*/runs/*.parquet"))
    line = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    want = set(sel[sel.drawn].run)
    if set(line.run) != want or len(line) != int(sel.drawn.sum()):
        raise ValueError(f"The check at the line is incomplete: missing {sorted(want - set(line.run))}.")
    pe, cnt = exact_p(line["ge"].to_numpy(), line["le"].to_numpy(), line.z_exact.to_numpy(), line.B.to_numpy())
    line = line.assign(p_exact=pe, draws_beyond=cnt, measured=cnt >= MIN_DRAWS, e=np.log10(line.p_spa / pe),
                       called_spa=line.p_spa <= thr, called_exact=pe <= thr)
    bars = line_bars(line)
    passed = {k: bool(bars[(bars.kind == k) & (bars.stat == "all")]["pass"].iloc[0]) for k in STATS}
    conservative = {k: bool((line.e[line.measured & (line.kind == k)] >= 0).all()) for k in STATS}
    kept = {k: passed[k] or conservative[k] for k in STATS}

    # ---- X13.1 the calls
    rep = pd.read_csv(step_dir(cfg, "x12_replication") / "summary.tsv", sep="\t").set_index("run")
    x11 = step_dir(cfg, "x11_overlap")
    rows = []
    for r in info.itertuples():
        t = tabs[r.run]
        p, within, pw_spa = calls(r.kind, t, thr)
        pw = pw_spa & kept.get(r.kind, False)
        if r.category == "Aim 1 tasks":
            before = int(pd.read_parquet(x11 / f"{r.run}.parquet").called_both.sum())
        else:
            before = int(t.called_primary.sum())
        pd.DataFrame({"idx": t.idx, "carriers": t.carriers, "z_sum": t.z_sum, "z_rank": t.z_rank, "p": p,
                      "called_run": within, "called_phenome": pw, "called_phenome_spa": pw_spa}).to_parquet(
            out / "calls" / f"{r.run}.parquet", index=False)
        rows.append({"run": r.run, "kind": r.kind, "category": r.category, "rule": RULE[r.kind], "strings": len(t),
                     "calls_run": int(within.sum()), "calls_run_pos": int((within & (t.z_sum > 0)).sum()),
                     "calls_run_neg": int((within & (t.z_sum < 0)).sum()), "calls_phenome": int(pw.sum()),
                     "calls_phenome_spa": int(pw_spa.sum()), "calls_run_x12_rule": before,
                     "min_p": float(p.min()), "checked_at_line": r.run not in SKIP and r.kind in STATS,
                     **replication(rep.loc[r.run], r.kind)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "runs.tsv", sep="\t", index=False)
    line.to_parquet(out / "line.parquet", index=False)
    bars.to_csv(out / "bars_line.tsv", sep="\t", index=False)
    pairs_path = step_dir(cfg, "x12_summary") / "pairs.tsv"
    summary = {"runs": len(info), "dropped_duplicates": DUPLICATES, "M": M, "threshold": thr,
               "line_band_centre": thr_line, "line_pass": passed, "line_conservative": conservative,
               "line_calls_kept": kept,
               "runs_with_phenome_call": int((tab.calls_phenome > 0).sum()),
               "runs_with_run_call": int((tab.calls_run > 0).sum()),
               "by_kind": {k: {"runs": int(len(g)), "with_run_call": int((g.calls_run > 0).sum()),
                               "with_phenome_call": int((g.calls_phenome > 0).sum()),
                               "calls_phenome": int(g.calls_phenome.sum())} for k, g in tab.groupby("kind")},
               "line_gpu_s": float(sum(pd.read_csv(f, sep="\t").gpu_wall_s.sum()
                                       for f in (S / "x13_line").glob("part*/timing.tsv"))),
               "z_vs_label_correlation": concordance(pd.read_csv(pairs_path, sep="\t"), set(info.run))}
    inputs = [step_dir(cfg, "x12_summary") / "phewas.tsv", step_dir(cfg, "x12_replication") / "summary.tsv",
              pairs_path, *line_prov, *parts]
    write_json(out / "summary.json", summary, inputs, {"step": "X13.1-X13.2"})
    for f in ("runs.tsv", "bars_line.tsv", "line.parquet"):
        write_provenance(out / f, inputs, {"step": "X13.1-X13.2"})
    pd.set_option("display.width", 250)
    print(bars.to_string(index=False))
    print(tab.drop(columns=["rule", "path"], errors="ignore").to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
