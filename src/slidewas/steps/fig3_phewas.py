"""Figure 3: a phenome-wide scan of TCGA-BRCA, and what related traits share.

a  Every string in every one of the 43 traits (3-byte strings, 474,643 tests), traits from the most significant to
   the least, one phenome-wide line (Bonferroni 5 % over all tests). Numbers above each trait: phenome-wide calls,
   higher (blue) over lower (red) with the label.
b  Correlation between the traits with a phenome-wide call: string z on disjoint halves of the patients below the
   diagonal, the two traits' labels above.
c  String-z correlation on disjoint halves against trait correlation, for every pair of traits (grey), and for the
   14 runs of the 11 prediction tasks (blue). Band: the same correlation with the labels permuted within site.

Two traits scanned on the same patients have correlated string z whenever their labels are correlated, with or
without signal, so b and c use the disjoint-halves correlation of `x25_splithalf`, which is 0 without signal. The
same-patients correlation (`x12_summary`) stays in the source data.

The replication of the calls in unseen sites is Fig. 4a (`fig4_external`).

    $PY -m slidewas.steps.fig3_phewas
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.fig1_overview import GRID, INK, INK2, MM, MUTED, NEG, POS, RULE, SURFACE, style
from slidewas.steps.fig2_calibration import axes_mm, fig_xy, label, letter
from slidewas.steps.x12_figure import SHORT
from slidewas.steps.x13_figure import TASK_NAME, THENNAVAN
from slidewas.steps.x13_runs import DUPLICATES, SUMMARY, by_significance
from slidewas.steps.x25_splithalf import STEP as SPLIT

OUT = REPO / "paper" / "figures"
NAME = "fig3-phewas"
CAP = 30
W_MM, H_MM = 183, 162
import slidewas.steps.fig2_calibration as _f2          # axes_mm, fig_xy, label and letter read the module's size

_f2.W_MM, _f2.H_MM = W_MM, H_MM
REP = "#1baf7a"                                          # replication (not a direction, so not blue or red)
KNOWN = {("ER_ihc", "T5_Basal"): "ER, Basal", ("age", "postmenopausal"): "age, postmenopausal",
         ("ER_ihc", "PR_ihc"): "ER, PR", ("T1", "T8"): "lobular, CDH1"}
SOMATIC = {"T6", "T7", "T8"}                              # TP53, PIK3CA, CDH1 mutation (MC3): marked with *
SURVIVAL_FLOOR = -np.log10(2e-6)
Y_SPLIT = 0.75                                           # panel c: range of the disjoint-halves correlation


def name(run):
    return TASK_NAME.get(run, SHORT.get(run, run)) + ("*" if run in SOMATIC else "") + ("†" if run in THENNAVAN else "")


def distinct_calls(calls_dir, runs) -> dict:
    """The distinct strings among the phenome-wide calls, and those called in two or more traits."""
    n = pd.concat([pd.read_parquet(calls_dir / f"{r}.parquet", columns=["idx", "called_phenome"])
                   .query("called_phenome").idx for r in runs]).value_counts()
    return {"calls": int(n.sum()), "distinct_strings": int(len(n)), "in_two_or_more_traits": int((n >= 2).sum())}


def task_runs(tab):
    """The 14 runs of the 11 prediction tasks: the Aim 1 runs, with the scan's label standing in for ER, PR, nodal."""
    return set(tab.run[tab.category == "Aim 1 tasks"]) | set(DUPLICATES.values())


# ----------------------------------------------------------------------------------------------------- panels
def panel_a(fig, tab, summ, calls_dir, x0, y0, w, h, rng):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    n = len(tab)
    for i, r in tab.iterrows():
        t = pd.read_parquet(calls_dir / f"{r.run}.parquet", columns=["p", "z_sum", "called_phenome"])
        y = -np.log10(np.clip(t.p.to_numpy(), 10.0 ** -CAP, 1))
        x = i + rng.uniform(-0.3, 0.3, len(t))
        c = t.called_phenome.to_numpy()
        z = t.z_sum.to_numpy()
        ax.scatter(x[~c], y[~c], s=0.35, color=MUTED, alpha=0.35, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(x[c & (z > 0)], y[c & (z > 0)], s=0.9, color=POS, linewidths=0, rasterized=True, zorder=3)
        ax.scatter(x[c & (z < 0)], y[c & (z < 0)], s=0.9, color=NEG, linewidths=0, rasterized=True, zorder=3)
        if r.kind == "survival":
            ax.hlines(SURVIVAL_FLOOR, i - 0.4, i + 0.4, color=INK2, lw=0.6, ls=":", zorder=4)
        for dy, sign, color in ((2.4, 1, POS), (0.6, -1, NEG)):
            k = int((c & (np.sign(z) == sign)).sum())
            if k:
                ax.text(i, CAP + dy, f"{k}", ha="center", va="bottom", fontsize=3.9,
                        color=color)
    ax.axhline(-np.log10(summ["threshold"]), color=INK2, lw=0.6, ls="--", zorder=4)
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(0, CAP + 4.8)
    ax.set_yticks(range(0, CAP + 1, 10))
    ax.set_xticks([])
    ax.set_ylabel(f"−log$_{{10}}$ p (capped at {CAP})", fontsize=5.5, labelpad=1.5)
    # key above the plot
    ky = y0 - 3.4
    kx = x0 + 2
    fig.lines.append(plt.Line2D([kx / W_MM, (kx + 4) / W_MM], [1 - ky / H_MM] * 2, transform=fig.transFigure,
                                color=INK2, lw=0.6, ls="--"))
    fig.text(*fig_xy(kx + 5, ky), f"phenome-wide threshold (Bonferroni 5 % over {summ['M']:,} tests)", ha="left",
             va="center", fontsize=4.8, color=INK2)
    for j, (c, t) in enumerate(((POS, "enriched with the label"), (NEG, "depleted"))):
        xx = kx + 58 + j * 38
        fig.patches.append(plt.Circle(fig_xy(xx + 1, ky), 0.55 / W_MM, transform=fig.transFigure, color=c))
        fig.text(*fig_xy(xx + 2.6, ky), t, ha="left", va="center", fontsize=4.8, color=INK2)
    fig.lines.append(plt.Line2D([(kx + 112) / W_MM, (kx + 116) / W_MM], [1 - ky / H_MM] * 2, transform=fig.transFigure,
                                color=INK2, lw=0.6, ls=":"))
    fig.text(*fig_xy(kx + 117, ky), "smallest exact p", ha="left", va="center", fontsize=4.8, color=INK2)
    return ax


def panel_matrix(fig, pairs, runs, x0, y0, size):
    """Correlation of the traits with a call: string z on disjoint halves of the patients below the diagonal, the
    two traits' labels above it."""
    n = len(runs)
    idx = {r: i for i, r in enumerate(runs)}
    z, lab = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for r in pairs.itertuples():
        if r.a in idx and r.b in idx:
            i, j = sorted((idx[r.a], idx[r.b]))
            z[j, i] = r.rho_split                  # lower triangle: row j > column i
            lab[i, j] = r.rho_label                # upper triangle
    m = np.where(np.tril(np.ones((n, n), bool), -1), z, lab)
    ax = axes_mm(fig, x0, y0, size, size)
    cmap = LinearSegmentedColormap.from_list("div", [NEG, SURFACE, POS])
    ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest", aspect="equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    names = [name(r) for r in runs]
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=4.2, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=4.2, color=INK2)
    ax.tick_params(length=0, pad=1)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=0.4)
    ax.tick_params(which="minor", length=0)
    for k in range(n):                                # the diagonal: the trait itself
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, color=GRID, lw=0))
    cax = axes_mm(fig, x0 + size + 3, y0, 2.4, size * 0.4)
    cax.imshow(np.linspace(1, -1, 64)[:, None], cmap=cmap, aspect="auto", extent=(0, 1, -1, 1))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([-1, 0, 1])
    cax.set_yticklabels(["−1", "0", "1"], fontsize=4.6, color=INK2)
    cax.tick_params(length=1.5, pad=2.5)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title("correlation", fontsize=4.6, color=INK2, loc="left", pad=2)


def panel_scatter(fig, pairs, task, called, x0, y0, w, h):
    """String-z correlation of two traits on disjoint halves of the patients, against the correlation of their labels."""
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    isk = pairs.a.isin(task) & pairs.b.isin(task)
    isc = pairs.a.isin(called) & pairs.b.isin(called)
    lim = float(pairs.perm_rho_split.abs().max())       # the control: labels permuted within site, all traits together
    ax.axhspan(-lim, lim, color=GRID, lw=0, zorder=1)
    ax.axvline(0, color=GRID, lw=0.5, zorder=1)
    #ax.text(0.03, 0.98, "gray band, labels permuted\nwithin site (no signal)", transform=ax.transAxes, ha="left",
    #        va="top", fontsize=4.6, color=INK2, linespacing=1.15)
    ax.scatter(pairs.rho_label[~isk], pairs.rho_split[~isk], s=1.6, color=MUTED, alpha=0.55, linewidths=0, zorder=2,
               rasterized=True)
    ax.scatter(pairs.rho_label[isk], pairs.rho_split[isk], s=3.2, color=POS, alpha=0.9, linewidths=0, zorder=3)
    offs = {("ER_ihc", "T5_Basal"): (5, -5, "left", "center"), ("age", "postmenopausal"): (-8, 7, "left", "bottom"),
            ("ER_ihc", "PR_ihc"): (-7, 7, "right", "center"), ("T1", "T8"): (4, -5, "left", "center")}
    for (a, b), txt in KNOWN.items():
        r = pairs[((pairs.a == a) & (pairs.b == b)) | ((pairs.a == b) & (pairs.b == a))].iloc[0]
        dx, dy, ha, va = offs[(a, b)]
        ax.annotate(txt.replace(", post", ",\npost"), (r.rho_label, r.rho_split), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=4.6, color=INK, linespacing=1.1,
                    arrowprops={"arrowstyle": "-", "color": RULE, "lw": 0.4, "shrinkA": 0, "shrinkB": 1})
    ax.set_xlim(-1, 1)
    ax.set_ylim(-Y_SPLIT, Y_SPLIT)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_yticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel("correlation of the two traits", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("correlation of string z\n(disjoint halves of the patients)", fontsize=5.5, labelpad=1.5,
                  linespacing=1.1)
    if pairs.rho_split.abs().max() >= Y_SPLIT:
        raise ValueError("A disjoint-halves correlation lies outside the range of panel c.")
    rho_all = spearmanr(pairs.rho_label, pairs.rho_split)[0]
    rho_task = spearmanr(pairs.rho_label[isk], pairs.rho_split[isk])[0]
    rho_called = spearmanr(pairs.rho_label[isc], pairs.rho_split[isc])[0]
    #ax.text(0.97, 0.16, f"all {len(pairs)} pairs of {len(set(pairs.a) | set(pairs.b))} traits, ρ = {rho_all:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=4.8, color=INK2)
    #ax.text(0.97, 0.09, f"{int(isk.sum())} pairs of task runs, ρ = {rho_task:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=4.8, color=POS)
    return {"spearman_all": float(rho_all), "pairs_all": int(len(pairs)), "spearman_task": float(rho_task),
            "pairs_task": int(isk.sum()), "spearman_called": float(rho_called), "pairs_called": int(isc.sum()),
            "control_max_abs": lim, "control_mean": float(pairs.perm_rho_split.mean()),
            "same_patients_spearman_all": float(spearmanr(pairs.rho_label, pairs.rho_z)[0]),
            "same_patients_control_spearman_all": float(spearmanr(pairs.rho_label, pairs.perm_rho_same)[0])}


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    OUT.mkdir(parents=True, exist_ok=True)
    sm = step_dir(cfg, SUMMARY)
    tab = by_significance(pd.read_csv(sm / "runs.tsv", sep="\t"))
    summ = json.loads((sm / "summary.json").read_text())
    pairs = pd.read_csv(step_dir(cfg, "x12_summary") / "pairs.tsv", sep="\t")
    kept = set(tab.run)
    pairs = pairs[pairs.a.isin(kept) & pairs.b.isin(kept) & pairs.rho_label.notna()].reset_index(drop=True)
    if len(pairs) != summ["z_vs_label_correlation"]["pairs"]:
        raise ValueError("The pairs of the kept runs do not match the summary's count.")
    split = pd.read_csv(step_dir(cfg, SPLIT) / "pairs.tsv", sep="\t")
    pairs = pairs.merge(split[["a", "b", "rho_split", "rho_split_sd", "perm_rho_same", "perm_rho_split"]],
                        on=["a", "b"], how="left", validate="one_to_one")
    if pairs.rho_split.isna().any():
        raise ValueError("A pair of traits has no disjoint-halves correlation (x25_splithalf).")
    task = task_runs(tab)
    calls_n = {r: int(pd.read_parquet(sm / "calls" / f"{r}.parquet", columns=["called_phenome"]).called_phenome.sum())
               for r in tab.run}

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    rng = np.random.default_rng(0)

    letter(fig, 0, 0, "a")
    label(fig, 6, 0.3, "Every string in every trait, most significant first", fontsize=6.5, fontweight="bold")
    ax = panel_a(fig, tab, summ, sm / "calls", 12, 12, 168, 56, rng)
    called_runs = [r for r in tab.run if (calls_n[r] > 0)]
    letter(fig, 0, 72, "b")
    label(fig, 6, 72.3, f"Strings find what the {len(called_runs)} traits with associations share", fontsize=6.5,
          fontweight="bold")
    label(fig, 6, 77.2, "below the diagonal, correlation of string z on disjoint halves of the patients, "
          "and above it, correlation of the two traits' labels", fontsize=4.8, color=INK2)
    panel_matrix(fig, pairs, called_runs, 34, 84, 62)
    letter(fig, 112, 72, "c")
    label(fig, 118, 72.3, "All pairs of traits", fontsize=6.5, fontweight="bold")
    cstat = panel_scatter(fig, pairs, task, set(called_runs), 124, 84, 52, 52)
    dstat = distinct_calls(sm / "calls", tab.run)

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    # source data
    calls = []
    for r in tab.itertuples():
        t = pd.read_parquet(sm / "calls" / f"{r.run}.parquet", columns=["z_sum", "called_phenome"])
        c = t.called_phenome.to_numpy()
        calls.append({"called_higher": int((c & (t.z_sum.to_numpy() > 0)).sum()),
                      "called_lower": int((c & (t.z_sum.to_numpy() < 0)).sum())})
    ta = pd.concat([tab[["run", "kind", "category", "rule", "strings", "min_p"]].reset_index(drop=True),
                    pd.DataFrame(calls)], axis=1)
    ta.insert(1, "trait", [name(r) for r in ta.run])
    ta.insert(0, "order", np.arange(1, len(ta) + 1))
    ta["task_run"] = ta.run.isin(task)
    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write(f"# Figure 3a: one row per trait, most significant first. Threshold {summ['threshold']:.4g} "
                f"(Bonferroni 5% over {summ['M']:,} tests). called_*: phenome-wide calls "
                f"({dstat['calls']:,} on {dstat['distinct_strings']:,} distinct strings, "
                f"{dstat['in_two_or_more_traits']:,} of them called in two or more traits). "
                "Per-string p and z: x13_summary_v3/calls/<run>.parquet\n")
        ta.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 3b (the 23 traits with calls) and 3c (all pairs): one row per pair of traits. "
                "rho_label: correlation of the two labels over patients labelled for both; rho_split: Spearman of "
                "string z of the two traits on disjoint halves of the patients, mean over 20 splits (plotted), with "
                "its SD over splits; perm_rho_split: the same with the labels permuted within site, all traits "
                "together (the band of 3c); rho_z: Spearman of string z on the same patients, over strings tested "
                "in both (not plotted: it follows rho_label without signal, as perm_rho_same shows)\n")
        out = pairs[["a", "b", "rho_label", "rho_split", "rho_split_sd", "perm_rho_split", "strings", "rho_z",
                     "perm_rho_same", "patients"]].copy()
        out["both_task_runs"] = out.a.isin(task) & out.b.isin(task)
        out.to_csv(f, sep="\t", index=False, float_format="%.6g")
    inputs = [sm / "runs.tsv", sm / "summary.json", step_dir(cfg, "x12_summary") / "pairs.tsv",
              step_dir(cfg, SPLIT) / "pairs.tsv"]
    for path in (pdf, png, src_path):
        write_provenance(path, inputs, {"step": "Figure 3", "panel_c": cstat, "calls": dstat})
    print(json.dumps({"traits": len(tab), "calls_total": int(ta.called_higher.sum() + ta.called_lower.sum()),
                      "calls": dstat, "panel_c": cstat}, indent=1))


if __name__ == "__main__":
    main()
