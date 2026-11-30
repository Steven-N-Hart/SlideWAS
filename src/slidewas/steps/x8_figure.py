"""X8.5 figure: purity against the effective number of strings, per referee; coverage; the controls.

    $PY -m slidewas.steps.x8_figure
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, write_provenance
from slidewas.steps.x2_figure import GRID, INK, INK2, MUTED, SURFACE, style, title

PQ, OPQ = "#2a78d6", "#eb6834"   # categorical slots 1-2, validated (light)
GIGA, VIR = "#1baf7a", "#6250d6"  # panel G only (referees, not codes): slots 3 and 7, validated with MUTED
NAMES = {"gigapath": "GigaPath (decides)", "virchow2": "Virchow2 (decides)", "uni_v2": "UNI v2 (lineage)",
         "ctranspath": "CTransPath (not DINOv2)"}


def family(code):
    return "opq" if code.startswith("opq") else ("pq3" if code.startswith("pq_m") else "pq")


def series(ax, df, x, y, lo=None, hi=None, chosen=None):
    """PQ and OPQ (2 parts) as lines, 3-byte PQ as a hollow point, the chosen code ringed."""
    for fam, col, lab in (("pq", PQ, "PQ, 2 parts"), ("opq", OPQ, "OPQ, 2 parts")):
        d = df[df.code.map(family) == fam].sort_values(x)
        ax.plot(d[x], d[y], color=col, linewidth=2, marker="o", markersize=5, label=lab, zorder=3)
        if lo is not None:
            ax.vlines(d[x], d[lo], d[hi], color=col, linewidth=1, zorder=2)
    d = df[df.code.map(family) == "pq3"]
    if lo is not None:
        ax.vlines(d[x], d[lo], d[hi], color=PQ, linewidth=1, zorder=2)
    ax.plot(d[x], d[y], linestyle="none", marker="o", markersize=7, markerfacecolor=SURFACE,
            markeredgecolor=PQ, markeredgewidth=1.6, label="PQ, 3 parts", zorder=4)
    if chosen is not None and chosen in set(df.code):
        r = df[df.code == chosen].iloc[0]
        ax.plot(r[x], r[y], linestyle="none", marker="o", markersize=13, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.2, zorder=5)
    ax.set_xscale("log")


CONTRASTS = (("pq_m3b8", "pq_b8"), ("opq_b7", "pq_b8"), ("opq_b6", "pq_b7"), ("pq_b8", "pq_b8_seed2"))


def contrasts(cfg, S):
    """Paired differences in purity (bootstrap over patients, the X8.2 draws), and OPQ minus PQ at the same
    effective number of strings (PQ curve interpolated in log strings; point estimates)."""
    from aim1 import seeds
    from slidewas.data import load_cohort
    from slidewas.referee import paired_boot, patient_mean
    co = load_cohort(cfg)
    lab = co.labelled()
    prov = json.loads((S / "x8_purity" / "scores_gigapath.npy.provenance.json").read_text())
    codes = prov["extra"]["codes"]
    pur = pd.read_csv(S / "x8_purity" / "purity.tsv", sep="\t")
    rows = []
    for ref in NAMES:
        scores = np.load(S / "x8_purity" / f"scores_{ref}.npy", mmap_mode="r")
        P = np.stack([patient_mean(np.nan_to_num(s), ~np.isnan(s), co.tile_patient, len(co.patients))[lab]
                      for s in (np.asarray(x) for x in scores)], 1)
        boot = paired_boot(P, seeds.rng("slidewas_x8_purity_boot", cohort=cfg["cohort"]), 2000)
        mean = np.nanmean(P, 0)
        for a, b in CONTRASTS:
            i, j = codes.index(a), codes.index(b)
            lo, hi = np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5])
            rows.append({"referee": ref, "contrast": f"{a} - {b}", "difference": mean[i] - mean[j], "lo": lo, "hi": hi})
        d = pur[pur.referee == ref]
        pq = d[d.code.str.match(r"^pq_b\d$")].sort_values("effective_strings")
        for r in d[d.code.str.startswith("opq")].itertuples():
            at = np.interp(np.log(r.effective_strings), np.log(pq.effective_strings), pq.purity, left=np.nan, right=np.nan)
            rows.append({"referee": ref, "contrast": f"{r.code} - PQ at {r.effective_strings:.0f} strings",
                         "difference": r.purity - at, "lo": np.nan, "hi": np.nan})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    con = contrasts(cfg, S)
    con.to_csv(S / "x8_purity" / "contrasts.tsv", sep="\t", index=False)
    write_provenance(S / "x8_purity" / "contrasts.tsv", [S / "x8_purity" / "purity.tsv"], {"step": "X8.5"})
    print(con.round(4).to_string(index=False))
    cov = pd.read_csv(S / "x8_coverage" / "coverage.tsv", sep="\t")
    pur = pd.read_csv(S / "x8_purity" / "purity.tsv", sep="\t")
    verdict = json.loads((S / "x8_purity" / "verdict.json").read_text())
    ctl = S / "x8_controls"
    ceil = pd.read_csv(ctl / "ceiling.tsv", sep="\t") if (ctl / "ceiling.tsv").exists() else None
    stain = pd.read_csv(ctl / "stain.tsv", sep="\t") if (ctl / "stain.tsv").exists() else None
    chosen = verdict["chosen"]
    pur = pur[pur.code != "pq_b8_seed2"]
    if ceil is not None:
        rows = []
        for ref in sorted(set(ceil.referee)):
            c = ceil[ceil.referee == ref].sort_values("coverage")
            for r in pur[pur.referee == ref].itertuples():
                at = np.interp(r.coverage, c.coverage, c.purity, left=np.nan, right=np.nan)
                rows.append({"referee": ref, "code": r.code, "coverage": r.coverage, "purity": r.purity,
                             "kmeans_purity_at_same_coverage": at, "ratio": r.purity / at})
        ratio = pd.DataFrame(rows)
        ratio.to_csv(S / "x8_purity" / "ceiling_ratio.tsv", sep="\t", index=False)
        write_provenance(S / "x8_purity" / "ceiling_ratio.tsv", [ctl / "ceiling.tsv"], {"step": "X8.5"})
        print(ratio.pivot(index="code", columns="referee", values="ratio").round(3).to_string())

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
    for ax, (letter, ref) in zip(axes[0], zip("ABCD", NAMES)):
        style(ax)
        d = pur[pur.referee == ref]
        series(ax, d, "effective_strings", "purity", "purity_lo", "purity_hi", chosen)
        v = verdict["referees"][ref]
        ax.text(0.98, 0.04, f"purest {v['purest']}\npick {v['pick']}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7.5, color=INK2)
        title(ax, letter, NAMES[ref])
        ax.set_xlabel("effective number of strings", fontsize=9, color=INK2)
        if letter == "A":
            ax.set_ylabel("purity: held-out cosine to the string mean", fontsize=9, color=INK2)
            ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2)

    ax = axes[1, 0]
    style(ax)
    c = cov[cov.code != "pq_b8_seed2"].copy()
    c["fam"] = c.code.map(family)
    series(ax, c[c.code.str.match(r"^(pq_b|opq_b|pq_m3)")], "effective_strings", "coverage_ge20", chosen=chosen)
    more = c[c.code.isin(["pq_m4b8", "pq_m6b8", "pq_m8b8"])]
    ax.plot(more.effective_strings, more.coverage_ge20, linestyle="none", marker="o", markersize=6,
            markerfacecolor=SURFACE, markeredgecolor=MUTED, label="PQ, 4-8 parts")
    ax.axhline(0.80, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.03, 0.81, "floor 0.80", transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK2, va="bottom")
    title(ax, "E", "Coverage (the floor decides)")
    ax.set_xlabel("effective number of strings", fontsize=9, color=INK2)
    ax.set_ylabel("share of a patient's tiles the scan tests", fontsize=9, color=INK2)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2)

    ax = axes[1, 1]
    style(ax)
    d = pur[pur.referee == "gigapath"].copy()
    for fam, col, lab in (("pq", PQ, "PQ, 2 parts"), ("opq", OPQ, "OPQ, 2 parts")):
        e = d[d.code.map(family) == fam].sort_values("coverage")
        ax.plot(e.coverage, e.purity, color=col, linewidth=2, marker="o", markersize=5, label=lab, zorder=3)
    e = d[d.code.map(family) == "pq3"]
    ax.plot(e.coverage, e.purity, linestyle="none", marker="o", markersize=7, markerfacecolor=SURFACE,
            markeredgecolor=PQ, markeredgewidth=1.6, label="PQ, 3 parts", zorder=4)
    r = d[d.code == chosen].iloc[0]
    ax.plot(r.coverage, r.purity, linestyle="none", marker="o", markersize=13, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=1.2, zorder=5)
    if ceil is not None:
        c = ceil[ceil.referee == "gigapath"].sort_values("coverage")
        ax.plot(c.coverage, c.purity, color=MUTED, linewidth=1.5, linestyle="--", marker="o", markersize=4,
                label="k-means in GigaPath (circular)", zorder=2)
    ax.axvline(0.80, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.805, 0.02, "floor 0.80", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2)
    ax.set_xlim(0.2, 1.02)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "F", "Purity against coverage (GigaPath)")
    ax.set_xlabel("coverage: share of a patient's tiles the scan tests", fontsize=9, color=INK2)
    ax.set_ylabel("purity in GigaPath", fontsize=9, color=INK2)

    ax = axes[1, 2]
    style(ax)
    if stain is not None:
        st = stain[stain.code.str.match(r"^pq_(b\d|m3b8)$")]
        for meas, col, ls, lab in (("gigapath_raw", GIGA, "-", "GigaPath"),
                                   ("gigapath_minus_colour", GIGA, ":", "GigaPath minus color"),
                                   ("virchow2_raw", VIR, "-", "Virchow2"),
                                   ("virchow2_minus_colour", VIR, ":", "Virchow2 minus color"),
                                   ("colour", MUTED, "--", "color histogram only")):
            d = st[st.measure == meas].sort_values("effective_strings")
            base = d[d.code == "pq_b4"].purity_sample.iloc[0]
            ax.plot(d.effective_strings, d.purity_sample - base, color=col, linestyle=ls, linewidth=2,
                    marker="o", markersize=3.5, label=lab)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xscale("log")
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "G", "Stain: the gain survives removing color")
    ax.set_xlabel("effective number of strings (PQ codes)", fontsize=9, color=INK2)
    ax.set_ylabel("purity gain over 4-bit PQ (1M-tile sample)", fontsize=9, color=INK2)

    ax = axes[1, 3]
    style(ax)
    if (ctl / "rare.tsv").exists():
        rare = pd.read_csv(ctl / "rare.tsv", sep="\t")
        rare = rare[rare.referee == "gigapath"]
        for code, col in dict.fromkeys([(chosen, INK), ("pq_b8", PQ), ("opq_b7", OPQ)]):
            d = rare[rare.code == code]
            if len(d):
                ax.plot(d.quartile, d.mean_string_score, color=col, linewidth=2, marker="o", markersize=5,
                        label=code + (" (chosen)" if code == chosen else ""))
        ax.set_xticks([1, 2, 3, 4], ["rarest", "2", "3", "commonest"])
        ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "H", "Rare strings (GigaPath)")
    ax.set_xlabel("quartile of the string's carriers", fontsize=9, color=INK2)
    ax.set_ylabel("mean score of a string", fontsize=9, color=INK2)

    fig.tight_layout(w_pad=2.0, h_pad=2.5)
    f = S / "x8_purity" / "figure.png"
    fig.savefig(f, dpi=150, facecolor=SURFACE)
    fig.savefig(REPO / "reports" / "figures" / "x8_frontier.png", dpi=150, facecolor=SURFACE)
    inputs = [S / "x8_purity" / "purity.tsv", S / "x8_coverage" / "coverage.tsv"]
    inputs += [ctl / n for n in ("ceiling.tsv", "stain.tsv", "rare.tsv") if (ctl / n).exists()]
    write_provenance(f, inputs, {"step": "X8.5"})
    print(f)


if __name__ == "__main__":
    main()
