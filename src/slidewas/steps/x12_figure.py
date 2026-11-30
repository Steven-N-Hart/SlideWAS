"""X12.6 figure: the PheWAS, the accuracy and calibration of the cheap null, and the cost per label.

    $PY -m slidewas.steps.x12_figure
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x2_figure import GRID, INK, INK2, MUTED, NEG, POS, SURFACE, style, title
from slidewas.steps.x10_figure import ABMIL, SW

SPA_C, NORM_C = SW, ABMIL          # validated pair of X10 (SlideWAS blue, orange)
CATS = ["stage", "demographics", "outcome", "pathology", "treatment", "collection", "negative control"]
SHORT = {"stage_III_IV": "stage III-IV", "stage_ordinal": "stage group", "pT3_T4": "pT3-T4", "pT2_plus": "pT2-T4",
         "pN_positive": "pN+", "pN2_N3": "pN2-N3", "pM1": "pM1", "nodes_positive_he": "positive nodes",
         "age": "age", "postmenopausal": "postmenopausal", "black_vs_white": "Black vs White",
         "asian_vs_white": "Asian vs White", "hispanic": "Hispanic", "OS": "OS", "PFI": "PFI", "DSS": "DSS",
         "DFI": "DFI", "with_tumor": "with tumor", "ER_ihc": "ER (IHC)", "PR_ihc": "PR (IHC)", "HER2_ihc": "HER2 (IHC)",
         "lobular_vs_ductal": "lobular vs ductal", "margin_positive": "margin +/close", "other_malignancy": "other cancer",
         "mastectomy": "mastectomy", "axillary_dissection": "axillary dissection", "radiation_adjuvant": "adj. radiation",
         "pharma_adjuvant": "adj. drugs", "prospective": "prospective", "dx_year": "year of diagnosis",
         "core_biopsy_dx": "core biopsy dx", "left_side": "left vs right"}
CAT_SHORT = {"demographics": "demogr.", "negative control": "neg. ctrl", "collection": "collection"}
KIND_LS = {"binary": "-", "continuous": "--", "survival": ":"}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    sm = step_dir(cfg, "x12_summary")
    ph = pd.read_csv(sm / "phewas.tsv", sep="\t")
    summ = json.loads((sm / "summary.json").read_text())
    acc = pd.read_parquet(sm / "accuracy.parquet")
    hist_dir = step_dir(cfg, "x12_phewas") / "null_hist"
    counts = pd.read_csv(step_dir(cfg, "x12_labels") / "counts.tsv", sep="\t").query("floor_pass")
    nulls = pd.read_parquet(step_dir(cfg, "x12_phewas") / "null.parquet")

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.62, wspace=0.28)

    # (A) PheWAS
    ax = fig.add_subplot(gs[0, :])
    style(ax)
    ph["cat"] = pd.Categorical(ph.category, CATS, ordered=True)
    ph = ph.sort_values(["cat", "label"]).reset_index(drop=True)
    thr = summ["phewas"]["phenome_threshold"]
    rng = np.random.default_rng(0)
    for i, r in ph.iterrows():
        t = pd.read_parquet(sm / f"phewas_{r.label}.parquet")
        pcol = "p_two_sum" if r.primary == "saddlepoint" else "p_exact_sum"
        y = -np.log10(np.clip(t[pcol].to_numpy(), 1e-30, 1))
        x = i + rng.uniform(-0.3, 0.3, len(t))
        c = t.called_primary.to_numpy()
        ax.scatter(x[~c], y[~c], s=2, color=MUTED, alpha=0.35, linewidths=0, rasterized=True, zorder=2)
        up = c & (t.z_sum.to_numpy() > 0)
        dn = c & (t.z_sum.to_numpy() < 0)
        ax.scatter(x[up], y[up], s=5, color=POS, linewidths=0, rasterized=True, zorder=3)
        ax.scatter(x[dn], y[dn], s=5, color=NEG, linewidths=0, rasterized=True, zorder=3)
        ax.hlines(-np.log10(0.05 / r.strings), i - 0.42, i + 0.42, color=INK2, linewidth=1.0, zorder=4)
        if r.calls_label:
            ax.text(i, min(y.max(), 29) + 0.6, f"{r.calls_label}", ha="center", fontsize=7, color=INK2)
    ax.axhline(-np.log10(thr), color=INK2, linewidth=0.8, linestyle="--", zorder=4)
    ax.text(len(ph) - 0.4, -np.log10(thr) + 0.3, "phenome-wide Bonferroni 5 % (saddlepoint labels only)", ha="right",
            fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(ph)))
    ax.set_xticklabels([SHORT[k] for k in ph.label], rotation=55, ha="right", fontsize=8, color=INK2)
    edges = ph.groupby("cat", observed=True).apply(lambda g: (g.index.min(), g.index.max()))
    for cat, (a, b) in edges.items():
        if a > 0:
            ax.axvline(a - 0.5, color=GRID, linewidth=1.2, zorder=1)
        ax.text((a + b) / 2, 28.6, CAT_SHORT.get(cat, cat), ha="center", fontsize=7.5, color=INK, fontweight="bold")
    ax.set_xlim(-0.6, len(ph) - 0.4)
    ax.set_ylim(0, 30.5)
    ax.set_ylabel("−log10 p, share sum (capped at 30)", fontsize=9, color=INK2)
    ax.scatter([], [], s=12, color=POS, label="called in the label, higher with it (cases, larger value, event)")
    ax.scatter([], [], s=12, color=NEG, label="called in the label, lower with it")
    ax.plot([], [], color=INK2, linewidth=1.0, label="Bonferroni 5 % within the label")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "A", f"PheWAS: 32 TCGA clinical labels × 3-byte strings ({summ['phewas']['strings_tested_total']:,} "
                   "tests). Each label's primary p (X12 reading); numbers: strings called (share and rank sums)")

    # (B) accuracy
    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    a = acc[acc.stat == "sum"]
    x = -np.log10(a.p_exact)
    ax.axhspan(-np.log10(2), np.log10(2), color=GRID, zorder=1)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.scatter(x, a.e_norm.clip(-3, 3), s=4, color=NORM_C, alpha=0.35, linewidths=0, rasterized=True, zorder=2,
               label="normal approximation (exact mean and sd)")
    ax.scatter(x, a.e_spa.clip(-3, 3), s=4, color=SPA_C, alpha=0.5, linewidths=0, rasterized=True, zorder=3,
               label="saddlepoint (X12)")
    ax.text(2.05, np.log10(2) + 0.05, "within a factor 2", fontsize=7, color=INK2)
    ax.set_ylim(-3.1, 3.1)
    ax.set_xlabel("−log10 exact p (permutations: 10⁶ for every label and run, 10⁸ for four labels)",
                  fontsize=9, color=INK2)
    ax.set_ylabel("log10 (approximate p / exact p), share sum", fontsize=9, color=INK2)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2, markerscale=3)
    title(ax, "B", "Accuracy against the exact test (strings with ≥ 100 draws beyond)")

    # (C) calibration: observed / expected count of null p below 10^-b
    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    kinds = dict(zip(counts.label, counts.kind))
    bounds = np.arange(1, 7)
    for kind in ("binary", "continuous", "survival"):
        labs = [k for k, v in kinds.items() if v == kind]
        tot = {m: np.zeros(len(np.load(hist_dir / f"{labs[0]}.npz")["bins"]) - 1) for m in ("spa_sum", "norm_sum")}
        n_tests = 0
        for k in labs:
            h = np.load(hist_dir / f"{k}.npz")
            for m in tot:
                tot[m] += h[m]
            g = nulls[nulls.label == k]
            n_tests += int(g.strings.sum())
        bins = np.load(hist_dir / f"{labs[0]}.npz")["bins"]
        for m, col in (("spa_sum", SPA_C), ("norm_sum", NORM_C)):
            ratio = [tot[m][bins[:-1] >= b - 1e-9].sum() / (n_tests * 10.0 ** -b) for b in bounds]
            ax.plot(bounds, ratio, KIND_LS[kind], color=col, linewidth=2, marker="o", markersize=4)
            ax.text(bounds[-1] + 0.12, ratio[-1] * {"binary": 1.18, "continuous": 0.82, "survival": 1.0}[kind] *
                    ({"binary": 1.0, "continuous": 1.0, "survival": 0.82}[kind] if m == "norm_sum" else
                     {"binary": 1.0, "continuous": 0.85, "survival": 1.25}[kind]), kind, fontsize=7, color=INK2,
                    va="center")
    ax.axhspan(0.75, 1.33, color=GRID, zorder=1)
    ax.axhline(1.0, color=MUTED, linewidth=0.6)
    ax.set_yscale("log")
    ax.set_xlim(0.8, 7.0)
    ax.set_xticks(bounds)
    ax.set_xticklabels([f"10⁻{b}" if b > 1 else "10⁻¹" for b in bounds])
    ax.set_xlabel("p threshold", fontsize=9, color=INK2)
    ax.set_ylabel("observed / expected count of p below the threshold", fontsize=9, color=INK2)
    ax.plot([], [], color=SPA_C, linewidth=2, label="saddlepoint")
    ax.plot([], [], color=NORM_C, linewidth=2, label="normal approximation")
    for kind, ls in KIND_LS.items():
        ax.plot([], [], ls, color=INK2, linewidth=1.5, label=kind)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2, ncol=2)
    n_scans = len(nulls)
    title(ax, "C", f"Calibration: {n_scans:,} null scans (labels permuted within site), share sum")

    fig.savefig(S / "x12_summary" / "figure.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    out = REPO / "reports" / "figures" / "x12_phewas.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    write_provenance(out, [sm / "phewas.tsv", sm / "accuracy.parquet", sm / "summary.json"], {"step": "X12.6 figure"})
    print(out)


if __name__ == "__main__":
    main()
