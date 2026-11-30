"""X13.3: the phenome-wide plot of the 43 traits (`x13_runs`, each trait once) under X13's rules,
most significant first with no grouping by source, one phenome-wide line over all of them, and the replication strip
(X12.7) under each run's rule. Draft of the paper's Fig. 3a-b.

    $PY -m slidewas.steps.x13_figure
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x12_figure import SHORT
from slidewas.steps.x2_figure import INK2, MUTED, NEG, POS, SURFACE, style, title
from slidewas.steps.x10_figure import SW
from slidewas.steps.x13_runs import SUMMARY, by_significance

TASK_NAME = {"T1": "lobular (re-review)", "T4": "HER2", "T5_LumA": "PAM50 LumA", "T5_LumB": "PAM50 LumB",
             "T5_Basal": "PAM50 Basal", "T5_HER2E": "PAM50 HER2E", "T6": "TP53", "T7": "PIK3CA", "T8": "CDH1",
             "T9": "HRD high", "T10": "leukocytes high"}
# Labels taken from the pathologist re-review and PAM50 calls of Thennavan et al. 2021 (Data S1), not from the TCGA clinical
# table: marked with a dagger. T1 and lobular_vs_ductal, T4 and HER2_ihc, name the same biology from different sources.
THENNAVAN = {"T1", "T4", "T5_LumA", "T5_LumB", "T5_Basal", "T5_HER2E"}
OUT = REPO / "paper" / "figures" / "drafts" / "phewas-scan-and-replication.png"
CAP = 30
NUM_Y, YTOP = CAP + 0.7, 32.5


def main():
    cfg = load_config()
    sm = step_dir(cfg, SUMMARY)
    tab = by_significance(pd.read_csv(sm / "runs.tsv", sep="\t"))
    summ = json.loads((sm / "summary.json").read_text())
    thr = summ["threshold"]
    n = len(tab)

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 0.36], hspace=0.06)

    # (A) the SWAS plot
    ax = fig.add_subplot(gs[0])
    style(ax)
    lp = summ["line_calls_kept"]
    floor = -np.log10(2e-6)
    rng = np.random.default_rng(0)
    for i, r in tab.iterrows():
        t = pd.read_parquet(sm / "calls" / f"{r.run}.parquet")
        y = -np.log10(np.clip(t.p.to_numpy(), 10.0 ** -CAP, 1))
        x = i + rng.uniform(-0.3, 0.3, len(t))
        c = t.called_phenome.to_numpy()              # phenome-wide calls only (as in Fig. 1a)
        z = t.z_sum.to_numpy()
        ax.scatter(x[~c], y[~c], s=2, color=MUTED, alpha=0.35, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(x[c & (z > 0)], y[c & (z > 0)], s=5, color=POS, linewidths=0, rasterized=True, zorder=3)
        ax.scatter(x[c & (z < 0)], y[c & (z < 0)], s=5, color=NEG, linewidths=0, rasterized=True, zorder=3)
        if r.kind == "survival":
            ax.hlines(floor, i - 0.42, i + 0.42, color=INK2, linewidth=1.0, linestyle=":", zorder=4)
        for dy, sign, color in ((6.5, 1, POS), (0, -1, NEG)):     # phenome-wide calls, higher over lower
            k = int((c & (np.sign(z) == sign)).sum())
            if k:
                ax.annotate(f"{k}", (i, NUM_Y), xytext=(0, dy), textcoords="offset points", ha="center",
                            va="bottom", fontsize=5.5, color=color)
    ax.axhline(-np.log10(thr), color=INK2, linewidth=0.8, linestyle="--", zorder=4)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, YTOP)
    ax.set_yticks(range(0, CAP + 1, 5))
    ax.set_ylabel(f"−log10 p, share sum (capped at {CAP})", fontsize=9, color=INK2)
    ax.scatter([], [], s=12, color=POS, label="called phenome-wide, higher with\nthe label (cases, larger value,\nevent)")
    ax.scatter([], [], s=12, color=NEG, label="called phenome-wide, lower with\nthe label")
    ax.plot([], [], color=INK2, linewidth=0.8, linestyle="--",
            label=f"Bonferroni 5 % over all {n} traits\n({summ['M']:,} tests)")
    ax.plot([], [], color=INK2, linewidth=1.0, linestyle=":", label="smallest exact p (10⁶ draws)")
    withdrawn = [k for k, v in lp.items() if not v]
    head = ("Rule of each run\n  binary: share sum, saddlepoint\n  continuous: share and rank\n    sums, saddlepoint (conservative\n    at the line)\n"
            "  survival: both sums, exact\n    test (cannot reach the line)\n\nNumbers above: phenome-wide calls,\n"
            "blue higher, red lower with the label")
    if withdrawn:
        head += "\n\nPhenome-wide calls withheld\n(inexact at the line): " + ", ".join(withdrawn)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=7.5, frameon=False, labelcolor=INK2,
                    title=head, title_fontsize=7.5, alignment="left")
    leg.get_title().set_color(INK2)
    ax.set_xticks(range(n))
    ax.tick_params(labelbottom=False)
    title(ax, "A", f"Every string in every trait: {n} TCGA-BRCA traits × 3-byte strings, most significant first")

    # (A, strip) replication in unseen patients and sites (X12.7), under each run's rule
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    style(ax2)
    for i, r in tab.iterrows():
        k = int(r.rep_calls)
        if k == 0 or not np.isfinite(r.rep_same_direction):
            ax2.text(i, 0.5, "–", ha="center", va="center", fontsize=9, color=INK2, zorder=5,
                     bbox={"fc": SURFACE, "ec": "none", "pad": 0.6})
            continue
        ax2.vlines(i, r.rep_ci_lo, r.rep_ci_hi, color=SW, linewidth=1.5, zorder=3)
        ax2.plot(i, r.rep_same_direction, "o", color=SW, markersize=5, markeredgecolor=SURFACE, markeredgewidth=0.8,
                 zorder=4)
        ax2.plot(i, r.rep_replicated_p05, "o", markerfacecolor="none", markeredgecolor=INK2, markersize=5,
                 markeredgewidth=1.0, zorder=4)
        ax2.text(i, 1.04, f"{k}", ha="center", va="bottom", fontsize=6, color=INK2)
    ax2.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax2.set_ylim(0, 1.18)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_yticklabels(["0 %", "50 %", "100 %"])
    ax2.set_ylabel("replication in\nthe unseen fold", fontsize=8.5, color=INK2)
    ax2.plot([], [], "o", color=SW, markersize=5, label="same direction\n(95 % interval)")
    ax2.plot([], [], "o", markerfacecolor="none", markeredgecolor=INK2, markersize=5,
             label="same direction and\none-sided p < 0.05")
    ax2.plot([], [], color=MUTED, linewidth=0.8, linestyle=":", label="chance for direction")
    leg2 = ax2.legend(loc="upper left", bbox_to_anchor=(1.005, 1.05), fontsize=7, frameon=False, labelcolor=INK2,
                      title="Calls on 3 training folds\n(numbers above), each checked\nin its unseen fold, "
                            "pooled over\nthe 5 folds; –: no call", title_fontsize=7, alignment="left")
    leg2.get_title().set_color(INK2)
    labels = [TASK_NAME.get(r, SHORT.get(r, r)) + (" (exact)" if k == "survival" else "")
              for r, k in zip(tab.run, tab.kind)]
    ax2.set_xticks(range(n))
    ax2.set_xticklabels(labels, rotation=60, ha="right", fontsize=7.5, color=INK2)

    fig.savefig(OUT, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(sm / "figure.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    write_provenance(OUT, [sm / "runs.tsv", sm / "summary.json"], {"step": "X13.3 figure"})
    print(OUT)


if __name__ == "__main__":
    main()
