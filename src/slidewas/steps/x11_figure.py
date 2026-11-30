"""X11.4 figure: overlap between tasks, agreement between runs, and site.

    $PY -m slidewas.steps.x11_figure
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, write_provenance
from slidewas.steps.x10_figure import ABMIL, SW
from slidewas.steps.x2_figure import GRID, INK2, MUTED, SURFACE, style, title

NAME = {"T1": "T1 lobular", "T2": "T2 ER", "T3": "T3 PR", "T4": "T4 HER2", "T6": "T6 TP53", "T7": "T7 PIK3CA",
        "T8": "T8 CDH1", "T9": "T9 HRD", "T10": "T10 leukocytes", "T11": "T11 nodes", "T5_LumA": "PAM50 LumA",
        "T5_LumB": "PAM50 LumB", "T5_Basal": "PAM50 Basal", "T5_HER2E": "PAM50 HER2E"}
OFFSET = {("T2", "T3"): (-6, 6, "right"), ("T1", "T8"): (6, -3, "left"), ("T6", "T5_Basal"): (-6, 6, "right"),
          ("T2", "T5_LumA"): (5, -12, "left"), ("T2", "T5_Basal"): (6, -3, "left")}
SHORT = {"T1": "lobular", "T2": "ER", "T3": "PR", "T6": "TP53", "T8": "CDH1", "T5_LumA": "LumA", "T5_Basal": "Basal"}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    pairs = pd.read_csv(S / "x11_overlap" / "pairs.tsv", sep="\t")
    known = pd.read_csv(S / "x11_overlap" / "known_pairs.tsv", sep="\t")
    att = pd.read_csv(S / "x11_attention" / "summary.tsv", sep="\t").set_index("task")
    site = pd.read_csv(S / "x11_site" / "score_site.tsv", sep="\t").set_index("run")
    split = pd.read_csv(S / "x11_site" / "split_score.tsv", sep="\t").set_index("run")

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10), gridspec_kw={"hspace": 0.34, "wspace": 0.42})

    ax = axes[0, 0]
    style(ax)
    lo, hi = pairs.null_lo.mean(), pairs.null_hi.mean()
    ax.axhspan(lo, hi, color=GRID, zorder=1)
    ax.text(-0.83, lo - 0.08, "null band (permuted labels)", fontsize=7, color=INK2)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.axvline(0, color=MUTED, linewidth=0.6)
    ax.plot(pairs.phi, pairs.rho_z, "o", color=SW, markersize=5, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)
    for _, r in known.iterrows():
        dx, dy, ha = OFFSET[(r.run_a, r.run_b)]
        ax.annotate(f"{SHORT[r.run_a]} / {SHORT[r.run_b]}", (r.phi, r.rho_z), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.85, 1.0)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("correlation of the two labels (phi), patients labelled for both", fontsize=9, color=INK2)
    ax.set_ylabel("Spearman correlation of string z, strings in both", fontsize=9, color=INK2)
    title(ax, "A", "Same strings, 14 runs: 91 pairs of phenotypes")

    ax = axes[0, 1]
    style(ax)
    order = ["T1", "T2", "T3", "T4", "T6", "T7", "T8", "T9", "T10", "T11"]
    y = np.arange(len(order))[::-1]
    a = att.loc[order]
    ax.axvspan(0.80, 0.95, color=GRID, zorder=1)
    ax.text(0.875, len(order) - 0.35, "partly stable", fontsize=7, color=INK2, ha="center")
    ax.plot(a.A_rho_median, y + 0.15, "D", color=ABMIL, markersize=6, label="ABMIL, another seed (same patients)")
    ax.plot(a.B_abmil_rho_median, y - 0.15, "D", markerfacecolor=SURFACE, markeredgecolor=ABMIL, markersize=6,
            label="ABMIL, another fold (other patients)")
    ax.plot(a.B_slidewas_rho_median, y - 0.15, "o", color=SW, markersize=6, label="SlideWAS, another fold")
    ax.set_yticks(y, [NAME[t] for t in order], fontsize=8)
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("median over patients of the Spearman correlation of tile scores", fontsize=9, color=INK2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "B", "Agreement of tile rankings between runs")

    runs = list(NAME)
    y = np.arange(len(runs))[::-1]
    ax = axes[1, 0]
    style(ax)
    s = site.loc[runs]
    ax.hlines(y, 0, s[["null_slidewas_q95", "null_abmil_q95", "null_mean_q95"]].max(axis=1), color=GRID, linewidth=6,
              zorder=1, label="null, 95th percentile")
    ax.plot(s.r2_mean, y, "o", markerfacecolor=SURFACE, markeredgecolor=MUTED, markersize=6, label="A0 mean pooling")
    ax.plot(s.r2_abmil, y, "D", color=ABMIL, markersize=6, label="A0 ABMIL")
    ax.plot(s.r2_slidewas, y, "o", color=SW, markersize=6, label="SlideWAS")
    ax.set_yticks(y, [NAME[r] for r in runs], fontsize=8)
    ax.set_xlabel("partial R² of site for the ranked test score, given the label", fontsize=9, color=INK2)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "C", "Site in each score, sites unseen in training")

    ax = axes[1, 1]
    style(ax)
    p = split.loc[runs]
    ax.hlines(y, p.auroc_other_part, p.auroc_full, color=MUTED, linewidth=1)
    ax.plot(p.auroc_full, y, "o", color=SW, markersize=6, label="X10 score, all strings")
    ax.plot(p.auroc_other_part, y, "o", markerfacecolor=SURFACE, markeredgecolor=SW, markersize=6,
            label="only strings that do not mark site")
    ax.set_yticks(y, [""] * len(y))
    ax.set_xlabel("test AUROC (pooled test folds)", fontsize=9, color=INK2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "D", "SlideWAS without the strings that mark site")

    fig.savefig(S / "x11_site" / "figure.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(REPO / "reports" / "figures" / "x11_claims.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    write_provenance(S / "x11_site" / "figure.png", [S / "x11_overlap" / "pairs.tsv", S / "x11_overlap" / "known_pairs.tsv",
                     S / "x11_attention" / "summary.tsv", S / "x11_site" / "score_site.tsv",
                     S / "x11_site" / "split_score.tsv"], {"step": "X11.4"})


if __name__ == "__main__":
    main()
