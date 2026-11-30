"""Extended Data Fig. 4: site audit of the SlideWAS score of each task.

a  The share of the strings a score uses that mark site (site test passing FDR on the training folds), and the
   share of the score's weight they carry, averaged over test patients.
b  Test AUROC on the pooled test folds with all strings, without the site-marked strings, and with the site-marked
   strings alone.

Both read $S/x11_site/split_score.tsv. Fig. 5d (`fig5_histology`) shows the site signal left in every method's
score.

    $PY -m slidewas.steps.ed_site
"""
import json

import numpy as np
import pandas as pd

from slidewas.io import load_config, step_dir
from slidewas.steps.ed_common import INK2, MUTED, POS, SURFACE, letter, new_figure, save, style
from slidewas.steps.fig1_overview import GRID

STEP = "Extended Data Fig. 4"
NAME = "ed-site"
# The 14 runs of the 11 prediction tasks, in the order of the Methods' task list (Fig. 5d uses the same order).
RUNS = {"T1": "Lobular vs ductal", "T2": "ER", "T3": "PR", "T4": "HER2", "T5_LumA": "PAM50 LumA",
        "T5_LumB": "PAM50 LumB", "T5_Basal": "PAM50 Basal", "T5_HER2E": "PAM50 HER2-enriched", "T6": "TP53",
        "T7": "PIK3CA", "T8": "CDH1", "T9": "HRD high", "T10": "Leukocyte fraction", "T11": "Nodal status"}


def tick_name(name: str) -> str:
    """A run name broken after its first word and after a hyphen: a tick label for a narrow column (Fig. 5d)."""
    return name.replace(" ", "\n", 1).replace("-", "-\n")


def audit(split: pd.DataFrame) -> pd.DataFrame:
    """One row per run, in the order of RUNS: the site-marked share of the strings a score uses and of its weight
    (%), and the test AUROC with all strings, without the site-marked strings and with them alone."""
    sp = split.loc[list(RUNS)]
    return pd.DataFrame({
        "run": sp.index, "trait": list(RUNS.values()), "p_threshold": sp.p_threshold.to_numpy(),
        "strings_used": sp.strings_used.to_numpy(), "strings_marking_site": sp.strings_marking_site.to_numpy(),
        "site_marked_strings_pct": (100 * sp.strings_marking_site / sp.strings_used).to_numpy(),
        "site_marked_weight_pct": (100 * sp.site_abs_share_mean).to_numpy(),
        "auroc_all": sp.auroc_full.to_numpy(), "auroc_without_site_marked": sp.auroc_other_part.to_numpy(),
        "auroc_site_marked_only": sp.auroc_site_part.to_numpy(),
        "auroc_change_without": (sp.auroc_other_part - sp.auroc_full).to_numpy()})


def rows_axes(ax, n):
    """An axis with one row per run, the first run on top."""
    style(ax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(np.arange(n))
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def panel_share(ax, t):
    y = np.arange(len(t))[::-1]
    rows_axes(ax, len(t))
    ax.set_yticklabels(t.trait[::-1], fontsize=5.5)
    ax.plot(t.site_marked_strings_pct, y, "o", color=INK2, markersize=3, markeredgewidth=0, label="strings used")
    ax.plot(t.site_marked_weight_pct, y, "D", markerfacecolor=SURFACE, markeredgecolor=INK2, markersize=2.7,
            markeredgewidth=0.6, label="score weight")
    ax.set_xlim(50, 85)
    ax.set_xticks([50, 60, 70, 80])
    ax.set_xlabel("site-marked share of each score (%)", fontsize=5.5, labelpad=1.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=5, handletextpad=0.1,
              borderaxespad=0.1, labelcolor=INK2, ncol=2, columnspacing=1.0)


def panel_auroc(ax, t):
    y = np.arange(len(t))[::-1]
    rows_axes(ax, len(t))
    ax.set_yticklabels([])
    ax.hlines(y, t.auroc_without_site_marked, t.auroc_all, color=MUTED, linewidth=0.7, zorder=1)
    ax.plot(t.auroc_all, y, "o", color=POS, markersize=3.3, markeredgewidth=0, zorder=3, label="all strings")
    ax.plot(t.auroc_without_site_marked, y, "o", markerfacecolor=SURFACE, markeredgecolor=POS, markersize=3.3,
            markeredgewidth=0.7, zorder=3, label="without site-marked strings")
    ax.plot(t.auroc_site_marked_only, y, "|", color=INK2, markersize=4, markeredgewidth=0.8, zorder=2,
            label="site-marked strings only")
    ax.set_xlim(0.55, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("test AUROC", fontsize=5.5, labelpad=1.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=5, handletextpad=0.1,
              borderaxespad=0.1, labelcolor=INK2, ncol=3, columnspacing=1.0)


def main():
    cfg = load_config()
    path = step_dir(cfg, "x11_site") / "split_score.tsv"
    t = audit(pd.read_csv(path, sep="\t").set_index("run"))

    fig = new_figure(66)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=0.07, left=0.135, right=0.985, top=0.9, bottom=0.115)
    ax = fig.add_subplot(gs[0])
    panel_share(ax, t)
    letter(ax, "a", x=-0.34, y=1.07)
    ax = fig.add_subplot(gs[1])
    panel_auroc(ax, t)
    letter(ax, "b", x=-0.035, y=1.07)

    save(fig, NAME, t, "site audit of each SlideWAS score, one row per run (x11_site/split_score.tsv); a: "
         "site_marked_strings_pct (share of the strings the score uses that mark site) and site_marked_weight_pct "
         "(share of the score weight they carry, mean over test patients); b: auroc_all, auroc_without_site_marked, "
         "auroc_site_marked_only (pooled test folds)", [path], STEP)
    er = t.set_index("run").loc["T2"]
    print(json.dumps({
        "site_marked_strings_pct": [float(t.site_marked_strings_pct.min()), float(t.site_marked_strings_pct.max())],
        "site_marked_weight_pct": [float(t.site_marked_weight_pct.min()), float(t.site_marked_weight_pct.max())],
        "auroc_change_without": [float(t.auroc_change_without.min()), float(t.auroc_change_without.max())],
        "ER": {"all": float(er.auroc_all), "without": float(er.auroc_without_site_marked),
               "site_marked_only": float(er.auroc_site_marked_only)}}, indent=1))


if __name__ == "__main__":
    main()
