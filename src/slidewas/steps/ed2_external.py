"""Extended Data Fig. 2: the label signal survives a vocabulary fitted on other studies.

a  Coverage and agreement (GigaPath, Virchow2) of TCGA under codebooks fitted on each of the 31 subsets of the five
   external studies (0.4M tiles, and all tiles), against the TCGA refit and its seed noise.
b  Agreement against effective strings: external fits against the TCGA frontier.
c  AUROC on the 11 prediction tasks with a codebook fitted only on other studies and with a second TCGA seed, minus
   the AUROC of the TCGA codebook, and the calls as a share of the TCGA codebook's (`x15_compare`).

    $PY -m slidewas.steps.ed2_external
"""
import numpy as np
import pandas as pd

from slidewas.io import load_config, step_dir
from slidewas.steps.ed_common import GIGA, INK, INK2, LW, MUTED, NEG, POS, RULE, SURFACE, VIR, letter, new_figure, save, style
from slidewas.steps.x14_figure import curve_table, short_name
from slidewas.steps.x14_figure import seed_noise

STEP = "Extended Data Fig. 2"
TASKS = {"T1": "lobular", "T2": "ER", "T3": "PR", "T4": "HER2", "T5": "PAM50", "T6": "TP53", "T7": "PIK3CA",
         "T8": "CDH1", "T9": "HRD", "T10": "leukocytes high", "T11": "nodal status"}
FLOOR = 0.80
MARK = {"b04": ("o", "0.4M tiles"), "full": ("s", "all tiles")}
OFFSET = {"b04": -0.17, "full": 0.17}


def main():
    cfg = load_config()
    vd = step_dir(cfg, "x14_verdict")
    curve = curve_table(pd.read_csv(vd / "curve.tsv", sep="\t"))
    ref = pd.read_csv(step_dir(cfg, "x14_reference") / "reference.tsv", sep="\t").set_index("fit")
    pur = pd.read_csv(step_dir(cfg, "x8_purity") / "purity.tsv", sep="\t")
    refit = pd.read_csv(step_dir(cfg, "x8_checks") / "refit.tsv", sep="\t").set_index("code")
    cov8 = pd.read_csv(step_dir(cfg, "x8_coverage") / "coverage.tsv", sep="\t").set_index("code")
    inputs = [vd / "curve.tsv", step_dir(cfg, "x14_reference") / "reference.tsv", step_dir(cfg, "x8_purity") / "purity.tsv",
              step_dir(cfg, "x8_checks") / "refit.tsv", step_dir(cfg, "x8_coverage") / "coverage.tsv"]

    fig = new_figure(140)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.5], hspace=0.4, wspace=0.3, left=0.075, right=0.985, top=0.965,
                          bottom=0.1)
    first = curve.drop_duplicates("x").set_index("x").sort_index()
    ticks = list(range(len(first)))
    ref0 = ref.loc["tcga_refit"]

    def band(ax, col, name=None):
        noise = seed_noise(ref, col)
        ax.axhspan(ref0[col] - 2 * noise, ref0[col] + 2 * noise, color="#e6e5e1", zorder=1, linewidth=0)
        ax.axhline(ref0[col], color=INK2, lw=0.6, zorder=2)

    def dots(ax, col, color):
        for b, (m, lab) in MARK.items():
            d = curve[curve.budget == b]
            ax.scatter(d.x + OFFSET[b], d[col], marker=m, s=6, color=color, linewidths=0, zorder=4)

    top = gs[0, :].subgridspec(2, 1, hspace=0.08, height_ratios=[1, 1.15])
    axc = fig.add_subplot(top[0])
    style(axc)
    band(axc, "coverage")
    axc.axhline(FLOOR, color=INK, lw=0.6, ls="--")
    axc.text(len(first) - 0.5, FLOOR + 0.002, "floor 0.80", fontsize=4.8, color=INK, ha="right", va="bottom")
    dots(axc, "coverage", INK2)
    axc.set_ylabel("coverage", fontsize=5.5)
    axc.set_xlim(-0.8, len(first) - 0.2)
    axc.set_ylim(0.795, 0.925)
    letter(axc, "a", x=-0.05)
    axa = fig.add_subplot(top[1], sharex=axc)
    style(axa)
    for col, color, lab in (("purity_gigapath", GIGA, "GigaPath"), ("purity_virchow2", VIR, "Virchow2")):
        band(axa, col)
        dots(axa, col, color)
        axa.text(len(first) - 0.3, ref0[col] - 0.004, lab, fontsize=5.5, color=color, ha="right", va="top",
                 fontweight="bold")
    axa.set_ylabel("agreement (cosine)", fontsize=5.5)
    axa.set_xticks(ticks)
    axa.set_xticklabels([short_name(first.studies[x]) for x in ticks], rotation=90, fontsize=4.2)
    axc.tick_params(labelbottom=False)
    ns = first.studies.str.count(r"\+").add(1)
    for ax in (axc, axa):
        for n in range(2, 6):
            ax.axvline(ns[ns == n].index.min() - 0.5, color="#e6e5e1", lw=0.6, zorder=0)
    h = [axa.scatter([], [], marker=m, s=6, color=INK2, linewidths=0) for m, _ in MARK.values()]
    axc.legend(h, [v[1] for v in MARK.values()], loc="upper right", fontsize=4.8, frameon=False, ncol=2,
               handletextpad=0.1, columnspacing=1.0, borderaxespad=0.1)
    axc.text(0.0, 1.0, "gray band, TCGA refit ± 2 × seed noise", transform=axc.transAxes, fontsize=4.8,
             color=INK2, va="bottom")

    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    for refname, lab, col in (("gigapath", "GigaPath", GIGA), ("virchow2", "Virchow2", VIR)):
        d = pur[(pur.referee == refname) & (pur.code != "pq_b8_seed2") & pur.code.str.match(r"^pq_(b\d|m3b8)$")]
        d = d.sort_values("effective_strings")
        ax.plot(d.effective_strings, d.purity, color=col, lw=LW, marker="o", ms=2, zorder=3)
        ax.scatter(curve.effective_strings, curve[f"purity_{refname}"], color=col, marker="x", s=5, linewidths=0.5,
                   zorder=4, alpha=0.8)
        ax.scatter([cov8.loc[c, "effective_strings"] for c in ("pq_b8", "pq_m3b8")],
                   [refit.loc[c, f"purity_refit_{refname}"] for c in ("pq_b8", "pq_m3b8")], marker="D", s=14,
                   facecolor="none", edgecolor=col, linewidths=0.7, zorder=5)
        ax.text(d.effective_strings.iloc[-1], d.purity.iloc[-1] + 0.01, lab + " ", color=col, fontsize=5.5,
                fontweight="bold", ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("effective number of strings", fontsize=5.5)
    ax.set_ylabel("agreement", fontsize=5.5)
    ax.plot([], [], color=INK2, marker="o", ms=2, lw=LW, label="TCGA codes, 4 bits to 3 bytes")
    ax.scatter([], [], marker="D", s=14, facecolor="none", edgecolor=INK2, linewidths=0.7, label="TCGA refit without the test fold")
    ax.scatter([], [], marker="x", s=5, color=INK2, linewidths=0.5, label="external fits (3 bytes)")
    ax.legend(loc="lower right", fontsize=4.6, frameon=False, handletextpad=0.3, borderaxespad=0.1)
    letter(ax, "b")

    cmp_ = pd.read_csv(step_dir(cfg, "x15_compare") / "compare.tsv", sep="\t").set_index("task").loc[list(TASKS)]
    inputs.append(step_dir(cfg, "x15_compare") / "compare.tsv")
    ax = fig.add_subplot(gs[1, 1])
    pos = ax.get_position()                                   # room on the right for the calls column
    ax.set_position([pos.x0 + 0.05, pos.y0, pos.width * 0.6, pos.height])
    style(ax)
    y = np.arange(len(cmp_))[::-1]
    for dy, col, lab, mk, key in ((0.14, POS, "external codebook", "o", "E"), (-0.14, INK2, "second seed", "D", "T2")):
        ax.scatter(cmp_[f"auroc_{key}"] - cmp_.auroc_T, y + dy, marker=mk, s=8, color=col, linewidths=0, label=lab,
                   zorder=3)
    ax.scatter(cmp_.lo_T - cmp_.auroc_T, y, marker="|", s=40, color=NEG, linewidths=0.9, zorder=4,
               label="TCGA 95% lower bound")
    ax.axvline(0, color=INK2, linewidth=0.6, alpha=0.5)
    for yi, r in zip(y, cmp_.itertuples()):
        ax.text(1.03, yi, f"{r.ratio_E:.2f} / {r.ratio_T2:.2f}", transform=ax.get_yaxis_transform(), fontsize=4.8,
                color=INK2, va="center", ha="left")
    ax.text(1.03, len(cmp_) - 0.2, "associations against TCGA's\n(external / seed 2)", transform=ax.get_yaxis_transform(),
            fontsize=4.6, color=INK2, ha="left", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([TASKS[k] for k in cmp_.index], fontsize=5)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(-0.075, 0.07)
    ax.spines["left"].set_bounds(-0.7, len(cmp_) - 0.3)
    ax.set_ylim(-0.7, len(cmp_) + 0.9)
    ax.set_xlabel("AUROC minus the TCGA codebook's AUROC", fontsize=5.5)
    ax.legend(loc="upper center", frameon=False, fontsize=4.6, handletextpad=0.2, borderaxespad=0.1, labelcolor=INK2,
              bbox_to_anchor=(0.45, -0.17), ncol=2, columnspacing=1.0)
    letter(ax, "c", x=-0.55)

    fits = curve[["fit", "studies", "budget", "effective_strings", "coverage", "purity_gigapath", "purity_virchow2"]
                 ].assign(panel="a,b")
    auroc = cmp_[["calls_T", "calls_E", "calls_T2", "auroc_T", "lo_T", "auroc_E", "auroc_T2", "ratio_E", "ratio_T2"]
                 ].reset_index().assign(panel="c")
    save(fig, "ed-external", pd.concat([fits, auroc], ignore_index=True),
         "panels a and b: the 62 external fits (31 subsets x 2 budgets); panel c: the 11 tasks (auroc_T, lo_T: TCGA "
         "codebook and its lower 95% bound; auroc_E: external codebook; auroc_T2: second TCGA seed)", inputs, STEP)


if __name__ == "__main__":
    main()
