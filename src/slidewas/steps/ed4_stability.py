"""Supplementary Fig. 2: tile rankings move between training runs, for ABMIL and for SlideWAS.

a  Median over patients of the within-patient Spearman correlation of tile scores: ABMIL with another seed (same
   patients), ABMIL from another fold (other patients), SlideWAS from another fold.
b  ABMIL with another seed: overlap of each slide's top 10 % of tiles (median over patients).

    $PY -m slidewas.steps.ed4_stability
"""
import numpy as np
import pandas as pd

from slidewas.io import load_config, step_dir
from slidewas.steps.ed_common import ABMIL, INK2, MM, MUTED, POS, RULE, letter, new_figure, save, style

NAME = {"T1": "lobular", "T2": "ER", "T3": "PR", "T4": "HER2", "T6": "TP53", "T7": "PIK3CA", "T8": "CDH1",
        "T9": "HRD", "T10": "leukocytes high", "T11": "nodal status"}
STEP = "Supplementary Fig. 2"


def main():
    cfg = load_config()
    d = step_dir(cfg, "x11_attention")
    t = pd.read_csv(d / "summary.tsv", sep="\t").set_index("task").loc[list(NAME)]
    y = np.arange(len(t))[::-1]
    fig = new_figure(62)
    gs = fig.add_gridspec(1, 2, wspace=0.08, left=0.115, right=0.985, top=0.9, bottom=0.17)

    ax = fig.add_subplot(gs[0])
    style(ax)
    ax.hlines(y, t.B_slidewas_rho_median, t.B_abmil_rho_median, color=RULE, lw=0.6, zorder=1)
    ax.scatter(t.A_rho_median, y + 0.17, marker="D", s=9, color=ABMIL, linewidths=0, label="ABMIL, other seed")
    ax.scatter(t.B_abmil_rho_median, y - 0.17, marker="D", s=9, facecolor="white", edgecolor=ABMIL, linewidths=0.7,
               label="ABMIL, other fold")
    ax.scatter(t.B_slidewas_rho_median, y - 0.17, marker="o", s=9, color=POS, linewidths=0, label="SlideWAS, other fold")
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[k] for k in t.index], fontsize=5.5)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_xlabel("median within-patient Spearman correlation of tile scores", fontsize=5.5)
    ax.legend(loc="upper left", fontsize=5, frameon=False, labelcolor=INK2, handletextpad=0.3, borderaxespad=0.2)
    letter(ax, "a", x=-0.27)

    ax = fig.add_subplot(gs[1])
    style(ax)
    ax.barh(y, t.A_top10_median, height=0.55, color=ABMIL, linewidth=0)
    for yi, v in zip(y, t.A_top10_median):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=4.8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_xlabel("overlap of a slide's top 10% of tiles, ABMIL with another seed", fontsize=5.5)
    letter(ax, "b", x=-0.05)

    src = t.reset_index()[["task", "A_patients", "A_rho_median", "B_abmil_rho_median", "B_slidewas_rho_median", "A_top10_median"]]
    src.insert(1, "trait", [NAME[k] for k in t.index])
    save(fig, "ed-stability", src, "one row per task, medians over patients (x11_attention); a: A_rho_median, "
         "B_abmil_rho_median, B_slidewas_rho_median; b: A_top10_median", [d / "summary.tsv"], STEP)


if __name__ == "__main__":
    main()
