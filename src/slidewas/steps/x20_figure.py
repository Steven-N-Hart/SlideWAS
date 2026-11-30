"""X20 figure (Supplementary Fig. 1): the somatic mutation scan, gene by gene.

a  Every string in every gene (3-byte strings, share sum, saddlepoint), genes from the most significant to the least;
   the line over the mutation scan alone, and the line over the 43 traits plus the genes.
b  The smallest p of each gene against its carriers (the 239 genes that pass the floor).
c  Replication of the calls made on the 3 training folds, in the unseen fold, gene by gene (genes with a call).

    $PY -m slidewas.steps.x20_figure
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x20_summary import X20_SUMMARY
from slidewas.steps.fig1_overview import INK, INK2, MM, MUTED, NEG, POS, RULE, SURFACE, style

OUT = REPO / "paper" / "figures"
NAME = "ed-mutations"
CAP = 30
LABEL_FROM = 6.9          # -log10 p of the genes named in a and b
ALSO_NAMED = ("BRCA1", "BRCA2", "MAP3K1")   # named below the cut-off as well
# a: label position (gene rank, -log10 p), joined to the gene by a thin line; b: offset in points, text alignment
A_LABELS = {"GATA3": (24, 14.0), "PIK3CA": (24, 12.8), "BRCA1": (24, 11.6), "BRCA2": (24, 10.4), "MAP3K1": (24, 9.2)}
B_OFFSETS = {"BRCA1": (-4, 3, "right"), "BRCA2": (3, 3, "left")}


def main():
    cfg = load_config()
    d = step_dir(cfg, "x20_mutations")
    sm = step_dir(cfg, X20_SUMMARY)
    tab = pd.read_csv(sm / "genes.tsv", sep="\t")
    summ = json.loads((sm / "summary.json").read_text())
    thr, thr_j = summ["threshold"], summ["threshold_with_43_traits"]
    rng = np.random.default_rng(0)
    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True})
    fig = plt.figure(figsize=(183 * MM, 112 * MM))
    plt.rcParams.update({"pdf.fonttype": 42})
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], hspace=0.42, wspace=0.28, left=0.07, right=0.985,
                          top=0.95, bottom=0.1)

    ax = fig.add_subplot(gs[0, :])
    style(ax)
    for i, g in enumerate(tab.gene):
        t = pd.read_parquet(d / "labels" / f"{g}.parquet", columns=["p_two_sum", "z_sum"])
        y = -np.log10(np.clip(t.p_two_sum.to_numpy(), 10.0 ** -CAP, 1))
        x = i + rng.uniform(-0.35, 0.35, len(t))
        c = t.p_two_sum.to_numpy() <= thr
        z = t.z_sum.to_numpy()
        ax.scatter(x[~c], y[~c], s=0.25, color=MUTED, alpha=0.35, linewidths=0, rasterized=True)
        ax.scatter(x[c & (z > 0)], y[c & (z > 0)], s=0.9, color=POS, linewidths=0, rasterized=True)
        ax.scatter(x[c & (z < 0)], y[c & (z < 0)], s=0.9, color=NEG, linewidths=0, rasterized=True)
    ax.axhline(-np.log10(thr), color=INK2, lw=0.6, ls="--")
    ax.axhline(-np.log10(thr_j), color=INK2, lw=0.6, ls=":")
    ax.text(len(tab) - 1, -np.log10(thr) + 0.5, f"mutation scan, Bonferroni 5 % over {summ['strings_tested_total']:,} tests",
            ha="right", va="bottom", fontsize=4.8, color=INK2)
    for i, r in tab.iterrows():
        if -np.log10(r.min_p) >= LABEL_FROM or r.gene in ALSO_NAMED:
            y = min(-np.log10(r.min_p), CAP)
            if r.gene in A_LABELS:
                ax.annotate(r.gene, (i, y), xytext=A_LABELS[r.gene], fontsize=4.6, color=INK, ha="left", va="center",
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=1, shrinkB=1))
            else:
                ax.text(i + 0.9, y + 0.3, r.gene, fontsize=4.6, color=INK, ha="left", va="bottom")
    ax.set_xlim(-1, len(tab))
    ax.set_ylim(0, 26)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(tab)} genes with at least 20 carriers and 20 non-carriers, most significant first", fontsize=5.5,
                  labelpad=2)
    ax.set_ylabel("−log$_{10}$ p", fontsize=5.5)
    ax.text(0.0, 1.03, "a", transform=ax.transAxes, fontsize=8, fontweight="bold")

    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    ax.scatter(tab.carriers, -np.log10(tab.min_p), s=5, color=INK2, linewidths=0, alpha=0.8)
    ax.axhline(-np.log10(thr), color=INK2, lw=0.6, ls="--")
    for r in tab.itertuples():
        if -np.log10(r.min_p) >= LABEL_FROM or r.gene in ALSO_NAMED:
            dx, dy, ha = B_OFFSETS.get(r.gene, (2.5, 1, "left"))
            ax.annotate(r.gene, (r.carriers, -np.log10(r.min_p)), xytext=(dx, dy), textcoords="offset points",
                        fontsize=4.6, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 350])
    ax.set_xticklabels(["20", "50", "100", "200", "350"])
    ax.minorticks_off()
    ax.set_xlabel("patients with a non-silent mutation in the gene", fontsize=5.5)
    ax.set_ylabel("smallest −log$_{10}$ p of the gene", fontsize=5.5)
    ax.text(-0.17, 1.05, "b", transform=ax.transAxes, fontsize=8, fontweight="bold")

    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    r = tab[tab.rep_calls > 0].sort_values("rep_calls", ascending=False).reset_index(drop=True)
    x = np.arange(len(r))
    ax.vlines(x, r.rep_ci_lo, r.rep_ci_hi, color="#1baf7a", lw=0.7)
    ax.scatter(x, r.rep_same_share, s=6, color="#1baf7a", linewidths=0, zorder=3)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    for i, row in r.iterrows():
        ax.text(i, 1.05, f"{int(row.rep_calls)}", ha="center", va="bottom", fontsize=3.8, color=INK2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(r.gene, rotation=90, fontsize=3.8)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(-0.8, len(r) - 0.2)
    ax.set_ylabel("same direction in the unseen fold", fontsize=5.5)
    ax.text(-0.17, 1.05, "c", transform=ax.transAxes, fontsize=8, fontweight="bold")

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    plt.rcParams.update({"pdf.fonttype": 42})
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write(f"# Supplementary Fig. 1: one row per gene, most significant first. Lines: Bonferroni 5% over "
                f"{summ['strings_tested_total']:,} strings of the genes ({thr:.4g}), or over these and the 43 traits "
                f"({thr_j:.4g}). calls: share-sum saddlepoint p at the first line; rep_*: calls on 3 training folds "
                "checked in the unseen fold, pooled over the 5 folds\n")
        tab.to_csv(f, sep="\t", index=False, float_format="%.6g")
    for path in (pdf, png, src_path):
        write_provenance(path, [sm / "genes.tsv", sm / "summary.json"], {"step": "Supplementary Fig. 1"})
    print(pdf)


if __name__ == "__main__":
    main()
