"""X10.3 figure: SlideWAS on 3-byte PQ strings against the Aim 1 references, for every task.

    $PY -m slidewas.steps.x10_figure
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, write_provenance
from slidewas.steps.x2_figure import INK2, MUTED, SURFACE, style, title

SW, ABMIL = "#2a78d6", "#eb6834"
LABEL = {"T1": "T1 lobular", "T2": "T2 ER", "T3": "T3 PR", "T4": "T4 HER2", "T5": "T5 PAM50 (macro)", "T6": "T6 TP53",
         "T7": "T7 PIK3CA", "T8": "T8 CDH1", "T9": "T9 HRD", "T10": "T10 leukocytes", "T11": "T11 nodes"}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"]) / "x10_summary"
    t = pd.read_csv(S / "scores.tsv", sep="\t")
    m = json.load(open(S / "t5_macro.json"))
    t = t[~t.run.str.startswith("T5_")]
    rows = t.set_index("run")[["auroc", "lo", "hi", "mean", "abmil", "diff_mean", "diff_mean_lo", "diff_mean_hi",
                               "diff_abmil", "diff_abmil_lo", "diff_abmil_hi"]]
    rows.loc["T5"] = [m["auroc"], *m["ci95"], m["auroc_mean"], m["auroc_abmil"], m["diff_mean"], *m["diff_mean_ci95"],
                      m["diff_abmil"], *m["diff_abmil_ci95"]]
    rows = rows.loc[list(LABEL)]
    ex = pd.read_csv(S / "exact.tsv", sep="\t").set_index("run").calls_both
    ex.loc["T5"] = ex[[f"T5_{c}" for c in ("LumA", "LumB", "Basal", "HER2E")]].sum()
    y = np.arange(len(rows))[::-1]

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.2, 1, 0.8]})
    ax = axes[0]
    style(ax)
    ax.hlines(y, rows.lo, rows.hi, color=SW, linewidth=1.2)
    ax.plot(rows["mean"], y, "o", markerfacecolor=SURFACE, markeredgecolor=MUTED, markersize=7, label="A0 mean pooling")
    ax.plot(rows.abmil, y, "D", color=ABMIL, markersize=6, label="A0 ABMIL")
    ax.plot(rows.auroc, y, "o", color=SW, markersize=7, label="SlideWAS, 3-byte PQ (95 % CI)")
    ax.set_yticks(y, [LABEL[r] for r in rows.index], fontsize=9)
    ax.set_xlabel("AUROC (T5: macro AUROC)", fontsize=9, color=INK2)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=INK2)
    title(ax, "A", "Performance, outer test folds")
    for ax, col, lab, letter in ((axes[1], "diff_abmil", "ABMIL", "B"),):
        style(ax)
        ax.axvline(0, color=INK2, linewidth=0.8)
        for d, c, off, nm in (("diff_mean", MUTED, 0.14, "mean pooling"), ("diff_abmil", ABMIL, -0.14, "ABMIL")):
            ax.hlines(y + off, rows[d + "_lo"], rows[d + "_hi"], color=c, linewidth=1.5)
            ax.plot(rows[d], y + off, "o", color=c, markersize=5, label=f"minus {nm}")
        ax.set_yticks(y, [""] * len(y))
        ax.set_xlabel("SlideWAS minus reference, AUROC (paired 95 % interval)", fontsize=9, color=INK2)
        ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK2)
        title(ax, letter, "Paired differences (not corrected across tasks)")
    ax = axes[2]
    style(ax)
    ax.barh(y, ex.loc[rows.index].to_numpy() + 1, color=SW, height=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y, [""] * len(y))
    for yy, v in zip(y, ex.loc[rows.index]):
        ax.text(v + 1.4, yy, f"{int(v)}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("strings called by the exact test (+1; share and rank sums)", fontsize=9, color=INK2)
    title(ax, "C", "Strings that differ, Bonferroni 5 %")
    fig.tight_layout(w_pad=1.5)
    f = S / "figure.png"
    fig.savefig(f, dpi=150, facecolor=SURFACE)
    fig.savefig(REPO / "reports" / "figures" / "x10_tasks.png", dpi=150, facecolor=SURFACE)
    write_provenance(f, [S / "scores.tsv", S / "t5_macro.json", S / "exact.tsv"], {"step": "X10.3"})
    print(rows.round(3).to_string())


if __name__ == "__main__":
    main()
