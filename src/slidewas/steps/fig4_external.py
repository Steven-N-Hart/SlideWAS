"""Figure 4: called strings replicate in unseen sites and in independent hospitals.

a  Replication in unseen sites: calls made on 3 training folds are checked in the held-out fold (each site is in one
   fold), pooled over the 5 folds, under each trait's own call rule (`x13_summary_v3`). Same-direction share with its
   95 % interval; a ring marks the share that is also one-sided p < 0.05.
b  Per trait-cohort pair (11): the share of testable phenome-wide TCGA calls that keep their direction in the cohort,
   against the same share for the uncalled strings TCGA tested for the trait (`x21_external`).

The AUROC with a codebook fitted on other studies is Extended Data Fig. 2c (`ed2_external`).
The orientation panels are in Extended Data Fig. 3 (`ed3_orientation`).

    $PY -m slidewas.steps.fig4_external
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.fig1_overview import INK, INK2, MM, MUTED, POS, SURFACE, style
from slidewas.steps.fig3_phewas import REP, name
from slidewas.steps.x13_runs import SUMMARY, by_significance

OUT = REPO / "paper" / "figures"
NAME = "fig4-external"
W_MM, H_MM = 183, 108


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def fig_xy(x, y):
    return x / W_MM, 1 - y / H_MM


def letter(fig, x, y, s):
    fig.text(*fig_xy(x, y), s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)


def label(fig, x, y, s, **kw):
    fig.text(*fig_xy(x, y), s, **{"ha": "left", "va": "top", "fontsize": 6, "color": INK, **kw})


# ----------------------------------------------------------------------------------------------------- data
def replication(S: Path):
    d = step_dir({"paths": {"S": str(S)}}, "x21_external")
    pairs = pd.read_csv(d / "pairs.tsv", sep="\t")
    calls = pd.read_parquet(d / "calls.parquet", columns=["cohort", "trait", "called_phenome", "testable",
                                                         "same_direction", "p_one", "stability"])
    return pairs, calls, [d / "pairs.tsv", d / "calls.parquet"]


def wilson(k, n, z=1.96):
    """The 95 % Wilson interval of a share."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ----------------------------------------------------------------------------------------------------- panels
def panel_hospitals(fig, pairs, x0, y0, w, row=4.8):
    """One axes per cohort side by side: the share of testable calls that keep the TCGA direction."""
    t = pairs[pairs.rule == "phenome"].reset_index(drop=True)
    slots = {"BCNB": (x0, "BCNB (1 site)"), "CPTAC-BRCA": (x0 + 83, "CPTAC-BRCA (15 sites)")}
    for cohort, g in t.groupby("cohort", sort=False):
        ax0, title = slots[cohort]
        rows = list(g.itertuples())
        ax = axes_mm(fig, ax0, y0, w, row * len(rows))
        style(ax)
        ys = np.arange(len(rows))
        for r, yy in zip(rows, ys):
            if r.testable == 0:
                ax.text(50, yy, "no testable associations", ha="left", va="center", fontsize=4.8, color=INK2)
                continue
            ok = bool(r.replicates)
            if r.testable >= 10:                # fewer testable calls: the share is shown without an interval
                lo, hi = wilson(r.same_direction, r.testable)
                ax.plot([lo * 100, hi * 100], [yy, yy], color=POS if ok else INK2, linewidth=0.8, zorder=2)
            ax.plot(r.same_share * 100, yy, marker="o", markersize=3.4, color=POS if ok else SURFACE,
                    markeredgecolor=POS if ok else INK2, markeredgewidth=0.8, zorder=3, clip_on=False)
            ax.plot(r.baseline_share * 100, yy, marker="|", markersize=5.5, color=INK, markeredgewidth=1.0, zorder=3)
            ax.text(103, yy, f"{r.testable} / {r.tcga_calls}", ha="left", va="center", fontsize=4.8, color=INK2)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([r.trait for r in rows], fontsize=5)
        ax.tick_params(axis="y", length=0, pad=1.5)
        ax.set_xlim(40, 100)
        ax.set_xticks([50, 75, 100])
        ax.set_xlabel("associations keeping the TCGA direction (%)", fontsize=5.5, labelpad=1.5)
        ax.text(0, 1.1, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, color=INK,
                fontweight="bold")
        ax.text(103, -1.2, "testable / total", ha="left", va="bottom", fontsize=4.6, color=INK2)
    ky = y0 + row * 6 + 11.5
    kx = x0 - 20
    for j, (kw, lab) in enumerate((({"marker": "o", "markersize": 3.4, "color": POS}, "associated strings (95% interval)"),
                                   ({"marker": "|", "markersize": 5.5, "markeredgewidth": 1.0, "color": INK},
                                    "non-significant strings"),
                                   ({"marker": "o", "markersize": 3.4, "markerfacecolor": SURFACE,
                                     "markeredgecolor": INK2, "markeredgewidth": 0.8},
                                    "fewer than 10 testable, or not replicating"))):
        xx = kx + (0, 48, 82)[j]
        fig.lines.append(plt.Line2D([(xx + 1.5) / W_MM], [1 - ky / H_MM], transform=fig.transFigure, linestyle="none",
                                    **kw))
        fig.text(*fig_xy(xx + 4, ky), lab, ha="left", va="center", fontsize=4.8, color=INK2)


def panel_unseen(fig, tab, x0, y0, w, h):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    n = len(tab)
    for i, r in tab.iterrows():
        k = int(r.rep_calls)
        if k == 0 or not np.isfinite(r.rep_same_direction):
            ax.text(i, 0.5, "–", ha="center", va="center", fontsize=5.5, color=INK2, zorder=5)
            continue
        ax.vlines(i, r.rep_ci_lo, r.rep_ci_hi, color=REP, lw=0.8, zorder=3)
        ax.plot(i, r.rep_same_direction, "o", color=REP, ms=2.6, mec=SURFACE, mew=0.4, zorder=4)
        ax.plot(i, r.rep_replicated_p05, "o", mfc="none", mec=INK2, ms=2.6, mew=0.5, zorder=4)
        ax.text(i, 1.07, f"{k}", ha="center", va="bottom", fontsize=3.9, color=INK2)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "50", "100"])
    ax.set_ylabel("same direction in\nthe unseen fold (%)", fontsize=5.5, labelpad=1.5, linespacing=1.1)
    labels = [name(r) + (" (exact)" if k == "survival" else "") for r, k in zip(tab.run, tab.kind)]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=5)
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.plot([], [], "o", color=REP, ms=2.6, label="same direction (95 % interval)")
    ax.plot([], [], "o", mfc="none", mec=INK2, ms=2.6, mew=0.5, label="and one-sided p < 0.05")
    ax.plot([], [], color=MUTED, lw=0.6, ls=":", label="chance")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=4.8, labelcolor=INK2,
              handletextpad=0.2, columnspacing=1.2, borderaxespad=0.05)
    #label(fig, x0 + 1, y0 - 8.2, "associations on 3 training folds (number above), each checked in its unseen fold, pooled over the 5 folds, with – for none, * for somatic mutation (MC3) and † for label from Thennavan et al. 2021", fontsize=4.8, color=INK2)


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, calls, rep_inputs = replication(S)
    sm = step_dir(cfg, SUMMARY)
    tab = by_significance(pd.read_csv(sm / "runs.tsv", sep="\t"))
    rep_inputs = rep_inputs + [sm / "runs.tsv"]

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    letter(fig, 0, 0, "a")
    label(fig, 6, 0.3, "Replication in sites unseen in discovery", fontsize=6.5, fontweight="bold")
    panel_unseen(fig, tab, 12, 15, 168, 18)
    letter(fig, 0, 54, "b")
    label(fig, 6, 54.3, "Replication in independent cohorts", fontsize=6.5, fontweight="bold")
    panel_hospitals(fig, pairs, 42, 66, 44)

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    src_path = OUT / f"{NAME}-source-data.tsv"
    unseen = tab[["run", "kind", "rep_calls", "rep_same_direction", "rep_ci_lo", "rep_ci_hi", "rep_binom_p",
                  "rep_replicated_p05"]].copy()
    unseen.insert(1, "trait", [name(r) for r in unseen.run])
    unseen.insert(0, "order", np.arange(1, len(unseen) + 1))
    with open(src_path, "w") as f:
        f.write("# Figure 4a: one row per trait, most significant first (the order of Fig. 3a). rep_*: calls on 3 "
                "training folds checked in the unseen fold, pooled over 5 folds\n")
        unseen.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 4b: replication by trait and cohort (phenome-wide and in-trait calls)\n")
        pairs.to_csv(f, sep="\t", index=False, float_format="%.6g")
    for path in (pdf, png, src_path):
        write_provenance(path, rep_inputs, {"step": "Figure 4"})


if __name__ == "__main__":
    main()
